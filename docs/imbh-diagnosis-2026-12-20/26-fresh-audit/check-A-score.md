# 26, check A. Second check of four claims about the score D (2026-12-24)

Scripts and tables: `$N/tmp/audit26/check-A-score/`. No fits were run: every number uses the existing orbit weights. My scorer was written before I opened the auditors' scripts: smooth (spline) velocity density per aperture, each star with its own speed factor and its own error, no cell stretching. It uses the project's star list, isochrone masses and model histograms, so it does not test those.
D is relative to a5_lib35:1 (CMC shape, no black hole, M/L 2.3); floor 1e-4. "c0" and "c-.075" are the two prior centres of the eta shift.

| D, my scorer, c0 / c-.075 | F814W < 18.5 (2536 stars) | F814W < 19.5 (5363) | project's score, 19.5 |
|---|---|---|---|
| 40" core, none (33:1) | 6.1 / 6.6 | 11.1 / 12.5 | 9.7 / 11.3 |
| CMC + 2e4 (38:1) | 14.3 / 13.6 | 25.2 / 22.2 | 24.4 / 21.8 |
| 40" core + 2e4 (33:6) | 3.6 / 3.0 | 15.2 / 12.9 | 15.4 / 13.4 |
| CMC + 3e4 (38:2) | 20.3 / 19.3 | 38.3 / 34.7 | 38.0 / 35.0 |
| 40" core + 3e4 (33:7) | 17.6 / 16.8 | 31.2 / 27.8 | 31.9 / 28.9 |

## Claim 1. The stretch widens too much: CONFIRMED as a bug; the size "up to 3" is REFUTED (it is at most 1.7)

- Gaussian of 18 km/s in the 7.2 km/s cells: asked for 1.0180, `stretch` gives 1.0237; asked for 1.0100, 1.0133. The excess is 30-40% of the asked change. A spline version gives 1.0177 and 1.0099.
- It is not compensated. I followed it through to the velocity width that a star's row implies: 18.432 km/s after sharpening, where 18.324 is right. Sharpening removes a constant cell term that exists at factor 1 too. The star's error kernel has nothing to do with it. Spline version: 18.323.
- Mean factors at shift 0 are 1.003 (bright) and 1.018 (18.5-19.5). The fitted eta shift absorbs most of the error: it acts like an eta about 0.04 too large, less than one prior width.
- Only the stretch replaced in the project's own `score()`, c0, F814W < 19.5: 38:1 24.4 -> 25.5, 38:2 38.0 -> 39.7, 33:6 15.4 -> 16.1, 33:7 31.9 -> 33.3, 33:1 9.7 -> 9.7. At c-.075 the change is <= 0.8, for F814W < 18.5 <= 0.4.
- Auditor 09's "3.0" is model 35:0 (+0.2 against -2.8). With only the stretch replaced it moves by 0.1 (-2.8 to -2.7). My own scorer also gives +0.2. The 3 therefore comes from the different treatment inside cells, not from the stretch.
- The bug slightly *helped* the black hole models. Not tested: the same function is in the fit terms (`eta_groups.widen`), so the refitted weights carry it as well.

## Claim 2. 3.8 sigma or 1.5 sigma: both numbers CONFIRMED; they answer different questions

| truth of the mock stars | cut | mock D (40" minus CMC) | observed | distance |
|---|---|---|---|---|
| CMC (300 mocks) | 19.5 | +11.2 +- 7.5 | 11.1 | 0.0 |
| 40" core (300) | 19.5 | -13.7 +- 6.9 | 11.1 | **3.6 sigma**, 0 of 300 reach it |
| CMC | 18.5 | +6.1 +- 5.0 | 6.1 | 0.0 |
| 40" core | 18.5 | -6.0 +- 5.4 | 6.1 | **2.3 sigma**, 1.0% reach it |
| 40" core of the second start grid (150) | 19.5 / 18.5 | -13.4 +- 8.0 / -5.9 +- 5.2 | 11.1 / 6.1 | 3.1 / 2.3 sigma |

Bootstrap of the real stars: D = 11.1 +- 7.3 (1.5 sigma) and 6.1 +- 4.5 (1.4 sigma). Resampling whole apertures: +- 11.5 and +- 6.9 (1.0 and 0.9 sigma).

- **Mock number:** "if the 40" model were exactly true, how unusual is this D?" It rejects that one fixed model.
- **Bootstrap number:** "would another star sample still prefer CMC, if neither model is exactly true?" It asks whether one model is truly closer to the stars.
- They must differ by about 2. If CMC is true, D scatters around +J, if the 40" core is true around -J, both with width about 2 sqrt(J). Observed D = +J is sqrt(J) widths from the second case and sqrt(J)/2 from zero. With J = 11: 3.3 and 1.7. There is no contradiction and no error in either.
- **Which to use.** For "this exact 40" model, with these weights, is not the truth": 3.6 sigma (2.3 at the Paper 1 cut), star noise only. For "the dark core has the CMC shape": 1.5 sigma, because both shapes are approximations and only one core size and mass was tried.
- Refitting on four mocks moved D by -7.1, -0.7, +10.8, +0.4 (`logs/b10.log`, black hole pair, scatter 7.4; 5.3 at < 18.5). If it is as large here, 3.6 becomes 2.5 sigma and 2.3 becomes 1.6. That transfer is an assumption.

## Claim 3. The eta >= 0 clamp: REFUTED as a cause of the exclusion

| F814W < 19.5, c0 / c-.075 | clamp, step 0.05 | clamp, step 0.01 | no clamp, step 0.01 |
|---|---|---|---|
| D(2e4), CMC | 25.2 / 22.3 | 25.2 / 22.2 | 25.2 / 22.2 |
| D(3e4), CMC | 38.5 / 34.8 | 38.3 / 34.7 | 38.3 / 34.1 |
| D(2e4), 40" core | 15.1 / 12.9 | 15.2 / 12.9 | 15.2 / 12.9 |
| D(3e4), 40" core | 31.3 / 27.9 | 31.2 / 27.8 | 31.2 / 27.3 |

- Largest change 0.7 (0.6 from the clamp, 0.2 from the step). For F814W < 18.5 nothing changes.
- The pile-up at -0.15 is mostly the 0.05 step. On the fine grid the heavy models sit at -0.12 (c0) and -0.14 to -0.16 (c-.075).
- With *no prior and no clamp* D(3e4) falls to 27.6 / 21.6 (CMC / 40") and D(2e4) to 18.3 / 10.6, at shifts of -0.19 to -0.27. Net eta is then about -0.06 to -0.14: faint stars *colder* than bright ones, against the measured +0.04 to +0.08. That is not a sensible nuisance; it shows that these models are too hot. 3e4 stays above 16 even so (< 18.5: 15.3 / 13.2).
- Not tested: Gemini's second point, weights fitted at shift 0 but scored at about -0.1. It needs refits.

## Claim 4. A 1% velocity scale: number CONFIRMED (D falls by 23-30% at < 19.5); 1% is NOT justified by distance or calibration

Scale s on all model velocities at R < 30", with a Gaussian prior, eta refitted, c0. Best s at the 1% prior is -1.2 to -1.8%.

| D against 35:1 | s = 0 | 0.2% | 0.5% | 1% |
|---|---|---|---|---|
| 2e4 CMC / 40", < 19.5 | 25.2 / 15.2 | 24.5 / 14.6 | 22.0 / 12.8 | 19.3 / 10.8 |
| 3e4 CMC / 40", < 19.5 | 38.3 / 31.2 | 37.0 / 30.0 | 32.6 / 26.2 | 27.8 / 21.9 |
| 2e4 CMC / 40", < 18.5 | 14.3 / 3.6 | 14.0 / 3.3 | 12.7 / 2.2 | 10.9 / 0.7 |
| 3e4 CMC / 40", < 18.5 | 20.3 / 17.6 | 19.6 / 17.1 | 17.4 / 15.1 | 14.1 / 12.1 |

- **Distance.** oMEGACat VI gives 5494 +- 61 pc, 1.1%; 5.43 kpc is 1.2% lower. But this moves *all* proper motions together, at 30-300" as much as in the core. It cannot make the core alone slower, and M/L takes it up (apart from the match to MUSE).
- **Calibration.** Only a scale error that differs between core and outer field matters. My estimate (arithmetic, not measured): listed errors wrong by 10% change the width by 0.08%; extra noise of 1-2 (km/s)^2 from the local correction by 0.1-0.3%. So 0.2-0.3% is justified, which lowers D by about 1-3.
- **Tying s to the outer stars.** 97,446 bright stars at 30-300" fix s to 0.12% (statistical). They ask for *faster* models, +0.9% (35:1) to +1.6% (39:2). Holding the core to that raises D(2e4 / 3e4, CMC, < 19.5) from 25 / 38 to 38 / 60. Using only 30-100" (s = -0.4 to +0.4%) gives 23 / 42. So a common scale error does not rescue a black hole.
- **Mass.** At fixed lengths mass goes as s^2: s = -1.3% is M/L 2.30 -> 2.24 and M_BH 2e4 -> 1.95e4. The masses hardly move; but "2e4 at s = -1.3%" is a lighter cluster. One M/L step of 0.1 is 2.2% in speed and costs 173 to 184 in the misfit to all data (35:0, 35:2), so -1.3% would cost about 60 there. With distance, PM masses go as D^3 (3.4% for 1.1%).

**New, and more important than the claim.** In all 11 models tested the best s rises with radius. For the nine at their adopted M/L: -0.7 to -1.3% at 30-60", +0.3 to +1.0% at 60-100", +1.3 to +2.2% at 100-300" (errors 0.4, 0.3, 0.2%). The fits miss the HST velocity widths by 1-2% in a smooth trend. That is a model or data-set tension, not a calibration error, and it is the honest reason to distrust D differences below about 10. One scorer only; I did not repeat it with plain dispersions.

## Smallest fixes
1. `stretch`: take differences of a cubic spline through the cumulative histogram at e / f (3 lines). Test: 1.018 must return 1.018 to 0.05%. Then rebuild the terms and refit 35:1, 33:6, 33:7 once.
2. Print D with the star bootstrap error, for both cuts. Write "the exact 40 arcsec model is rejected at 2.3 (< 18.5) to 3.6 sigma (< 19.5), star noise only; the preference for the CMC shape is 1.5 sigma".
3. Leave the clamp. A step of 0.05 is good enough for D; print the fitted shift from the parabola.
4. No free 1% scale in the core. Use 0.3%, or fit one scale with the stars at 30-300", and show the radial trend of s for every model.

**Not checked:** refits of any kind; the eta prior and isochrone masses; proper motion choice (raw or corrected); the cause of the radial trend; the MUSE side of the distance.
