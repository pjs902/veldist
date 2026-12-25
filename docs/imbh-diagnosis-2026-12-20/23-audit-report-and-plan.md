# 23. What the audits and tests showed, and the plan (2026-12-21)

**Status: proposal. No grid starts before the user approves it.** Evidence: audits `22-audit-2026-12-21-{A..G}`, and the tests below.

## Answer (rewritten 2026-12-24 16:30 UTC after the independent audit, doc 26 summary)

**Observed data, HST R < 30", exact star likelihood, faint-star extra speed fitted. D = extra misfit against the best model without a black hole.**
- **No black hole is detected in the binned stars, and none up to ~2e4 Msun is ruled out.** With the baseline stars F814W < 18.5: 1e4 and 2e4 allowed (D 0-3), 3e4 at the limit (15-17 +- 6). With F814W < 19.5: 2e4 undecided (11-15), 3e4 worse by 28-34 +- 9.
- **Update 23:30 UTC (R3-6, 20 refitted mocks):** the D values cannot be read with the old limits (allowed 5, excluded 16). For 3e4 with an 80" remnant core the observed D is +7 (< 18.5) and +13 (< 19.5); a cluster without a black hole gives +11 and +20, a cluster with that black hole +2 and +2 (scatter 4 to 8). The observed value lies half way: **the binned stars do not tell no black hole from 3e4 Msun.** Only the fast stars separate them.
- **Update 00:45 UTC, 25 Dec (R3-7, one start grid):** a nearly axisymmetric cluster (p 0.998 instead of 0.975) fits the kinematics of all data better by about 110, with or without a black hole, and there 3e4 costs only +3 in D. The cluster shape was fixed in all tests above. **Confirmed on a second start grid (R3-9, 01:55 UTC; `a5_lib60`, 02:27 UTC).**
- **Update 03:47 UTC, 25 Dec (R3-10, 90 certified refitted mocks in the nearly axisymmetric shape + R3-8 calibrated joint curve):**
  - **`5e4` Msun is rejected** even with a 100" remnant core: observed `D(5e4)` (`+28.4/+27.4` at `<18.5`, `+44.6/+42.4` at `<19.5`; Grid 2 `+30.5/+29.6`, `+46.7/+45.2`) sits **`+3.0-3.1 sigma`** (`<18.5`) and **`+5.5-5.6 sigma`** (`<19.5`) above `5e4` mocks (`-13.6/-14.7 +- 13.8`, `-23.0/-27.3 +- 12.5`).
  - **`3e4` Msun stands dead center:** observed `D(3e4)` (`+3.2/+3.1`, `+3.1/+2.9`) lies **`+0.4 sigma`** from `3e4` mocks (`+1.5 +- 4.3`, `+1.5 +- 3.6`).
  - **No BH (`0 Msun`, CMC lump):** observed `D(3e4)` lies **`-1.6 sigma`** below no-BH mocks (`+9.3 +- 3.8`) at `<18.5` (modest preference for `2-3e4`, not a standalone bright-star detection) and **`-4.0 to -4.2 sigma`** below no-BH mocks (`+20.7 +- 4.4`) at `<19.5`.
  - **Joint bulk + fast-star likelihood (R3-8, exact oblate MGE, R3-10 calibrated, `F814W < 18.5`):** best **`2.0-3.0e4 Msun`** (`J_full = 0.0` at `3e4` for 7 stars `A-G` and at `2-3e4` for 12 stars `A-L`); `0` excluded by `Delta = 32-36` (`18-29` in conservative `floor`), `4e4` at `Delta = 8-10`, `5e4` excluded by `Delta = 18-22` (`60-64` at `<19.5`). Goold+26 central dispersion (`22.7 +1.9/-1.7 km/s` inside 3") matches all `2-5e4` models within `<0.8 sigma`.
  - **Radial trend resolved:** `mge_refit_sea` more than doubled the `(150-200") - (30-60")` dispersion step (`+1.07% -> +2.62%` corrected) relative to the old MGE at fixed shape/remnants — an outward-rising `M/L(r)` signature from mass segregation (bright outer Gaia stars fall off faster than total mass).
- **These limits are conditional.** Every black hole model so far also had much more dark mass inside 20" than the model without one, one or few M/L, and one fixed cluster shape. **Update 20:15 UTC (R3-1, mean of three start grids):** a 1.6e4 black hole in place of the central lump has D +1 to +2 (< 18.5) and +7 (< 19.5). With the remnants spread out so that the mass inside 20" stays realistic, 2e4 has +4 to +5 and +14 to +16, 3e4 has +9 and +16. Nothing up to 3e4 is excluded, nothing is preferred over no black hole. The earlier exclusion of 3e4 came from the extra dark mass, not from the black hole. The mass terms cost black hole models another 40 to 80, but this number is set by errors we chose (17 to 234 for 3e4 when they are doubled or halved); D itself moves by < 2 (R3-4).
- **Dark mass inside 20" (0.5 pc): about 1.5-3e4 Msun**; a spherical Jeans model gives 2.3e4 for the same profile. Its nature is open: a black hole and a dark cluster of up to 0.2 pc look the same (B11, A10). The best "no black hole" profile holds a 1.6e4 lump 0.13 pc wide, left by a simulation that had a ~5e4 black hole; it is not a physical remnant cluster we can point to.
- **Excluded (D 36-43):** 3.9e4 with compact remnants, and the CMC remnants with their 4.9e4 black hole. The wide cores without a black hole (60" with 4e5, 92" with 2.7e5) fit badly, but their M/L scans ended too early to call them excluded.
- **The fast stars need compact mass:** best 2-3e4, 1e4 worse by ~9, none worse by 38-62 (stray stars, depth and centre free). Minimum 1.6e4 / 2.3e4 / 3.3e4 for the Goold+26 / HB26 / AvdM10 centres; the last rests on one radial velocity of star C. Chance that any of the seven is unrelated: ~14%, for C 1%.
- Published limits to confront: Haberle+24 > 2.1e4 (99%, with accelerations), HB26 > 3.2e4 (99%, stars bound to the black hole alone), Goold+26 minimum 1.66e4.

**What limits the answer**
- *Star noise:* 5-9 in D; orbit noise 2-3.5 per start grid. The preference for the CMC shape over a 40" core is 1.5 sigma.
- *M/L and its gradient:* the data sets ask for different velocity scales, and all models miss the HST widths in a smooth radial trend (1-2%). An M/L rising inwards was not tested; in a Jeans model it removes the case against 3e4.
- *Star density:* the refitted density fits all kinematics better (by 135, one start grid); tracer and potential must be changed together (R2-6 to R2-9).
- *Calibration:* the limits 5 and 16 were set with fixed weights; refitted mocks are needed.
- *Outer field:* only R < 30" is used for the black hole question (R1-5).

## Tests finished 2026-12-21 and early 2026-12-22

Delta = kinchi2(M_BH = 3.9e4 model) - kinchi2(165 Msun model), weights refit, one fixed model pair. Negative favours the black hole.

| mock data | black hole true | no black hole true | gap |
|---|---|---|---|
| all stars, noise-free | -84 | +126 | 210 |
| all stars, through veldist (2 seeds) | +12, +29 | +90, +91 | 71 |
| all stars, HST star counts, no veldist (2 seeds) | -44, -85 | +186, +121 | 218 |
| all stars, counts, errors from the true model (1 seed) | -15 | +149 | 163 |
| F814W < 18.5, noise-free | -10 | +28 | 38 |
| F814W < 18.5, star counts (2 seeds) | -13, -14 | +7, **-9** | 12 |

1. **The orbit models can recover a black hole; the HST histogram step loses it.** Taking the errors from the true model does not help, so the error formula is not the cause. Not yet separated: veldist itself, and the mock flaw (stars drawn uniformly inside cells, 1-2% too broad beyond 30"). The count mocks have no velocity errors, and in them only HST is noisy.
2. **F814W < 18.5 has little power on M_BH for this pair.** One of two no-black-hole mocks picks the wrong model.
3. **Axisymmetric twins** (8 re-solves, cut18.5): triaxial is better by 91-110 (198-336 with all stars). The axisymmetric models were never tuned, so this is an upper limit.
4. **Point against extended dark mass** (same runs): a 15k point costs -4 (triaxial) and -11 (axisymmetric) on cut18.5; it cost +71 triaxial on all stars. A 30k point is worse than a 15k one by 133 and 150.
5. **160 Grid v3 models re-solved on cut18.5.** Best per M_BH class, relative to the overall best:

| M_BH (Msun) | models | kinematic chi2 | total chi2 (with mass) |
|---|---|---|---|
| <= 1e3 | 80 | +131 | +10 |
| 1e3-1e4 | 17 | +103 | 0 |
| 1e4-2e4 | 23 | +202 | not in the best 12 |
| 2e4-3e4 | 27 | 0 | +0.1 |
| >= 3e4 | 13 | +206 | not in the best 12 |

   The two best kinematic fits (030_010, 030_011) are the only models with M/L < 2.36, and no low-M_BH model was run there. Against the next-best model (019_002) they gain mostly in Gaia (-55) and MUSE (-36), little in HST (-9), and they lose it all in the mass rows. This fits a colder bright sample asking for less stellar mass; it is not a black hole detection. **Grid v3 does not cover the best-fit region of the bright sample.** The old "-31.6" is withdrawn.

6. **Linked bins** (`linked_bins.py`, four all-star mocks, fixed weights, same model pair). The mocks match the star rows exactly here, so the mock flaw plays no part.

| HST statistic | gap | offset (0 = unbiased) | truth picked |
|---|---|---|---|
| exact star likelihood | 370 | -7 | 4/4 |
| veldist, independent cells (current) | 68 | +55 | 2/4 |
| veldist, cells linked by the star information | 294 | +58 | 4/4 |
| same links, computed at the mean orbit model | 338 | +12 | 4/4 |
| veldist, linked at the mean fit of the 30 nearest apertures (chosen) | 309 | +13 | 4/4 |
| binned stars, Poisson | 314 | +2 | 4/4 |

   The covariance of the stored posterior draws is unusable (100 draws for 529 cells, and it includes the prior).

7. **Full covariance with refitted weights** (2026-12-22, `resolve_linked.py`, chosen statistic of item 6, full 529 x 529 matrix per aperture, all eight solves converged).

| Delta | black hole true | no black hole true | gap | offset |
|---|---|---|---|---|
| kinematic, independent cells | +12, +29 | +90, +91 | 71 | +55 |
| **kinematic, full covariance** | **-62, -51** | **+170, +174** | **228** | **+57** |
| kinematic, star counts (for comparison) | -44, -85 | +186, +121 | 218 | +45 |
| with mass terms, full covariance | +4, +14 | +259, +269 | 255 | +136 |

   - Truth picked in 4 of 4 on kinematics, but the offset is half of the half-gap, so the "bias well below the signal" rule is **not met**.
   - The offset is not specific to veldist: star counts show it too, and noise-free data give +21.
   - The mass terms favour the no-black-hole model by 65-95 in every mock, whichever model is true. The mocks kept the real mass targets instead of those of the true model, so the truth cannot fit its own mock (noise-free mass chi2 254 and 186, not 0). How much of the kinematic offset this causes is not tested.
   - Checks: control reproduces the independent-cell chi2 (8874.57); two solvers agree on one full-covariance solve (285542.7028). ADMM stalls on the null model; use mode `wseqp`.

8. **Priors** (2026-12-22).
   - *Orbit-weight prior* (`lambda_scan.py`, mock G_imbh_s0, full covariance, total chi2 with mass terms): Delta is +4.3 at production strength and +4.3 to +3.6
     from 0.001x to 10x. A flat prior gives +4.2; neighbour smoothing at the same strength +3.9. Smoothing 100x stronger gives +31 but costs 230-360 in fit. It does not
     cause the offset. (Neighbour smoothing at 10x did not converge for the null model and is not used.) The kinematic part alone was not separated.
   - *Veldist prior* (`linked_bins.py`, fixed weights): binned stars with error blur, no prior and the Poisson likelihood is the least biased binned statistic
     (gap 314, offset +2, 4/4). The same data as a Gaussian chi2 around a prior-free histogram fails (offsets of hundreds to thousands, wrong picks): empty cells
     get almost infinite weight. So the prior can go only if the likelihood is Poisson, re-expanded around the current orbit model.

## Verdicts of the testable theories (doc 24)

| test | question | verdict |
|---|---|---|
| A1 | did mixed masses in the mocks cause the lean against the black hole? | no (+53 remains); they did cause the wrong mass terms |
| A1b | is that lean central? | mostly not: +17 +- 8 of +53 inside 30" |
| A4b, A4c | is Delta on real data stable against new libraries? | yes, with drift: +148, +138, +123; absolute chi2 is not converged (-360 to -390 at twice the orbits) |
| A5, A5b | does orbit discreteness matter? | yes: too few orbits and a spiky mock, both |
| A6 | central signal, independent cells | undecided (-23 / +24) |
| A6b (i) | central signal, full covariance | passed; exact Poisson values -60 to -118 / +51 |
| A6b (ii) | is the lean in the statistic itself? | less than half: +22 of +53 (noise-free); the rest appears when noisy data are refitted |
| A7 | does a density error flip the answer? | no flip, but the fit becomes useless |
| A9 | do stray stars destroy the central signal? | no, if they are modelled |
| A8 | noisy mocks with independent libraries | **passed: right model 4/4 inside 30" (mean 41 and 74)**; all data fail to separate the models in one of two IMBH mocks (-0.6) |
| A11 | can a 0.2 pc dark cluster bind the fast stars? | no: ~1.2e5 Msun needed; rests on stars A and C |
| B6 | do finer central pixels and the fast tail add signal to the binned stars? | **no**: +2 to +13% |
| B7 | which black hole mass can the binned stars exclude? | **passed**: without a black hole, 3 sigma upper limit 2.1-2.2e4 (F814W < 19.5), 3.0-3.1e4 (< 18.5); with 3.9e4, 2 sigma range 1.8-5.8e4 (< 19.5). Star noise only |
| B8, B8b | is the lean of the four noisy mocks away from a black hole a fault? | **no, bad luck** (1000 new samples per truth: midpoint within 1.6 of the expected value). Coverage of the 2 sigma range 91% instead of 95%, so Delta < 5 is used; formally undecided |
| B9 | is the black hole mass right if the remnants differ from the model? | **undecided, close to a kill**: concentrated remnants without a black hole look like ~1.5e4 (rise 3.9, kill at 4); spread-out remnants are fine (0.4). The binned mass carries -1.5e4 / +0.5e4 from this |
| B11 | what mass do the binned stars measure? | **passed**: the total mass inside ~20" (0.5 pc), to about -60 / +40% (2 sigma) once the remnant profile is free (B15); inside 3" only an upper limit of 3.3-3.8e4. Confirmed by B14 |
| B14 | does that mass follow the truth in other mocks? | **passed**: mass inside 20" right to +1 and +10% (rise 0.0-0.5), order kept. The black hole mass of one mock is 1.8e4 too high and its truth rejected by 4.8: quote the mass inside 20", not M_BH |
| B13 | can a dark cluster that binds the fast stars survive? | **passed for 0.03 and 0.05 pc**: it evaporates in 7-330 Myr (isolated-cluster formula); 0.2 pc undecided for white dwarfs, but it needs more mass than the binned stars allow |
| B12 | what do a black hole and a dark cluster look like? | figure `figs/b12_two_cases.pdf`: either needs 1.3-4.0e4 Msun inside 3" (0.08 pc) if all seven fast stars are bound; ordinary remnants give ~0.1e4. A 0.03 pc cluster differs by ~1 km/s in dispersion |
| B15 | can the binned stars tell compact remnants from cored remnants plus a black hole? | **passed: they cannot** (misfit differs by 1.7-1.9): with no black hole, cored models return a false 2.0e4 and reject zero by ~3.4 sigma. The compact template comes from a CMC run with a ~5e4 black hole, so it is not a physical case without one. The mass must be given per remnant profile; outer stars may tell the profiles apart (B16) |
| B16 | which physical case supplies the mass inside 20"? | **mock passed** (2026-12-24): a flat core without a black hole is recovered (0.53e4 inside 20" true, misfit there +0.4, limit 1; range up to 1.3e4), and the present null is worse by 18 for that truth. Old statistic on the real data: a 60" core of 2e5 without a black hole beats the null by 71 (10658 against 10729). Real data, accepted statistic: see the answer at the top; numbers in doc 25 |
| R1-9 | does the wrong star density hide a black hole? | **undecided, small**: dark mass inside 20" 3-4e3 too low (F814W < 18.5), nothing for < 19.5, if M/L is free; M/L 8% too low |
| R2-3, R2-4 | how large is orbit noise, and do more orbits remove it? | +-4 in D (undecided by 0.1); **twice the orbits: killed**, average over start grids instead |
| R2-5 | do the independent-cell weights of Gaia, MUSE and RVS matter? | **passed: no** (D changes by <= 1.1, M/L by < 0.02); full covariance is kept as standard |
| B10 | does refitting the orbits to noisy data shift the answer? | **passed: no** (mean shift +1 +- 4, limit 6; the separation of the truths does not shrink) |
| | *sigma values below are sqrt(gap) / 2, the chance of a wrong sign; the expected rejection of the wrong model is twice that (star noise only, doc 24)* | |
| B4, B5 | do fainter stars help if their extra speed is part of the model? | some: F814W < 19.5 gives 2.2-2.5 sigma, all stars 2.9-3.3 (exact likelihood; the first B4 numbers were twice too large) |
| B1 | can F814W < 18.5 stars alone separate 3.9e4 from 0? | **no**: 1.7-2.1 sigma expected (exact likelihood; first estimate 2.6-3.1) |
| B3 | do the hotter faint stars bias the black hole test inside 30"? | F814W < 18.5: no (shift <= 3); 19.5-20: up to 18-33; all stars: **up to 68, towards a black hole** |
| C1 | is the bright-star preference for a black hole a preference for low M/L? | **passed**: null model 4829 at M/L 2.26, best old model 4904 (black hole 2.5e4) |
| C2 | new stellar density (+26% inside 100") | undecided: 40-80 worse in chi2, limit 90; does not stand in for central dark mass (shift 3) |
| A12 | do the binned stars reject clusters that bind the fast stars? | 2" (0.05 pc): undecided, 16.7 +- 7.8, ~2 sigma; 4": fit did not converge |
| A13 | A8 with stray stars in mocks and statistic | **passed: 4/4 (mean 39 and 72)** |
| A10 | black hole against a dark cluster of 0.05 or 0.20 pc, same mass | **cannot be told apart** (-0.3 +- 2.1, -9.5 +- 7.6): the binned fit measures central dark mass only |

## Tests still to do, in order

1. A8 passed: M_BH is judged on HST inside 30" with the full covariance. Field stars and bad measurements are in that statistic (A13 passed).
2. Density: decide which one is right, then refit (C2).
3. Combine binned and fast stars for clusters of 1-4": A12 gives only ~2 sigma against 0.05 pc. A 4" fit that converges is still missing.
4. Mass recovery with truths outside the grid (B2); bright stars only (B1); M/L 2.30-2.40 at low M_BH (C1).
5. Real data with the accepted statistic (C3, C4).

## What the audits changed

| earlier claim | verdict |
|---|---|
| central star-by-star likelihood measures M_BH | wrong: 18k with no inner dark mass, 10k with half and ~0 with all of it fit equally well |
| fin0/15k is the best central model | unsupported: it wins only after the member rule removes every M_BH = 100 model |
| stars A and C cannot be bound without extra mass | holds: 98 and 115 km/s against v_esc 69-81 |
| magnitude mix caused the black hole penalty | unsupported: a random subset of equal size behaves like the cut |
| triaxiality is measured | unsupported: best models sit at the sampling edge (u = p) |
| total stellar-mass black hole mass 2.98e5 Msun | not a measurement: refitting the star counts moves as much mass |
| kappa = 0.69 and sigma_mc = 2.08 as error bars | wrong: use the scatter of mocks |
| data dispersions and frames | hold to ~1%; Gaia error factor at 200-300" is too large (5.2 adopted, 3.3 measured) |

## Plan

**Update 2026-12-22:** the plan below was written before the library tests. A8 has passed; runs 2-4 wait for the stray-star component and the density decision; run 3 needs more orbits per model, so its cost must be estimated again.

**Method (user, 2026-12-21: keep veldist, use the full covariance).** Model the potential with orbits; compare HST with the veldist histograms through their full cell-to-cell covariance (item 7). Star counts per aperture are the fallback. The remaining offset must be explained before a grid. Baseline sample F814W < 18.5, because it matches the stars MUSE and Gaia see. M_BH comes from two parts: the bulk gives the central dark mass, and the fast stars give the minimum compact mass.

**Main alternative: mean and variance per aperture (5 rows instead of 529).** Simpler still, and it picked the truth in 4 of 4 mocks, but only with fixed weights. It runs in the same test; if it does as well as counts, use it.

**Rejected: Grid v5 as designed** (~5,500 core-h). Same edges, same histograms, and it would not answer the M_BH question.

**Runs**

| # | run | cost | decides |
|---|---|---|---|
| 1 | Redraw the mocks smoothly, with velocity errors. Compare veldist, counts and moments on both samples | re-solves only, a few hours on two nodes | the HST statistic |
| 2 | ~20 models: M/L 2.30-2.40 with low M_BH, tuned axisymmetric, wider viewing angles | ~130 core-h | geometry and grid ranges |
| 3 | Grid: CMC and Plummer dark profiles, ~60 models each, M_BH = 0, 0.5, 1, 2, 3, 4.5e4 | ~800 core-h | central dark mass per profile |
| 4 | Re-solve the best ~40 on mocks with M_BH = 0 and 2e4 | re-solves only | the error bar |
| 5 | Minimum M_BH that binds the fast stars, in every grid model | minutes | the lower limit |

**Stopping rules**
- Run 1: a statistic must pick the truth in every all-star mock, for both truths. If none does, the bulk gives M(<10") only.
- Run 2: if tuned axisymmetric models come within 100 of the best triaxial one, use axisymmetric. Otherwise fix one triaxial shape. p is not a free grid parameter either way.
- Run 4: if the mocks do not separate 0 from 2e4, report M(<10") and the fast-star limit, and no bulk M_BH.
- After run 5, write.

**Cut from Paper 1:** hybrid likelihood, core star-by-star fit, accelerations, kappa and per-shell temperatures, pfseq and pfcusp profiles, free dark radius, GP and pocoMC (three or four parameters need only a profile), LVM, exact likelihood.

## Paper (~12 pages, 7 figures)

**Claim:** orbit models fix the central dark mass of omega Cen but not how much of it is a black hole; the fast stars require a compact mass of at least X.
1. Data and why F814W < 18.5
2. Model, statistic and mock recovery
3. Global results: M/L, shape, M(<r), anisotropy and rotation
4. M_BH: bulk profile per dark profile, fast-star limit, effect of the assumed centre
5. Discussion: comparison with HB26 and Haberle+24

X is ~1.4e4 (cored) or ~0.95e4 (compact) at the AvdM10 centre, and 0.85e4 or 0.60e4 with a free centre. These use Grid v4 potentials and must be redone in run 5.

## Decisions for the user

1. HST statistic. *Decided by the user 2026-12-21: veldist with the full covariance. Open: the offset (item 7).*
2. Drop the core star-by-star fit as the flagship. *Recommended: yes; use the fast-star limit.*
3. Drop free p; fix the shape from run 2. *Recommended: yes.*
4. Count the `gaia_source_environment` sources in the density profile. *Recommended: yes; they are 17-19% of G < 18 stars at 300-560".*
5. RVS. *Recommended: keep, in one line; it is the only line-of-sight set beyond ~6'.*

## Not checked

One model pair carries all the mock results. Solver convergence of the hybrid runs, fast-star membership and the CMC run behind the dark profile are also open. If more bulk sensitivity to M_BH is wanted, the principled route is to fit faint stars as a second tracer in the same potential; that is not in this plan.
