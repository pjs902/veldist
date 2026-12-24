# 24. Testable theories, predictions and limits

**From 2026-12-24 the tests, limits and results are in doc 25 (rounds of test, fix, simplify); the short answer is at the top of doc 23.**

Rule: a test runs only if its result can kill a theory. The prediction and the limit are committed before the result is read. Limits are not
moved afterwards. A result between the limits counts as "undecided" and names the next test.

Delta = chi2(IMBH model) - chi2(null model), kinematic, weights refitted, fixed pair (3.9e4 and 165 Msun). gap = mean Delta(null true) -
mean Delta(IMBH true); offset = midpoint, 0 if unbiased. **Expected noise:** for a correct chi2, sd(Delta) = 2 sqrt(|mean Delta|), i.e. ~21 per mock at
|Delta| ~ 115, so ~11 on the offset of four mocks. Limits below use this.

## A. Is the method right?

| # | theory | prediction if true | killed if | then |
|---|---|---|---|---|
| A1 | The offset (+57) comes from mocks that mix model kinematics with real masses | own-mass mocks: offset within +-20; noise-free, the true model reaches total chi2 < 10; the mass terms stop favouring the null in the IMBH mocks | offset > +37, or the truth cannot fit its own noise-free mock | true: statistic accepted. Killed: test A2, A4 for the cause |
| A2 | The Gaussian form of the statistic adds part of the offset | Poisson bins, refitted: offset at least 10 lower than the full covariance, gap not smaller by > 10% | offset changes by < 10 | true: use Poisson. Killed: keep veldist + full covariance (simpler) |
| A3 | Delta scatters only by star noise | sd over 10 seeds per truth 12-35 | outside that range | killed: error bars must come from mocks, not from chi2 |
| A4 | Orbit-library noise is unimportant | sd(Delta) over 5 library seeds < 10 | sd > 20 | killed: every Delta needs several libraries |

Already killed: "the orbit-weight prior causes the offset" (Delta moves by < 1 over a factor 10^4 in strength, one mock, total chi2).

## B. Can the data answer the question?

| # | theory | prediction if true | killed if | then |
|---|---|---|---|---|
| B1 | F814W < 18.5 stars can separate 3.9e4 from 0 | |mean Delta| / sd >= 3, i.e. gap >= 72 | gap < 32 (2 sigma); scaling the noise-free runs gives ~41 | killed: all stars carry the M_BH result, bright stars are the check |
| B2 | The grid recovers M_BH when the truth is not a grid model | mocks at 0 and 2e4: truth inside the 68% range in >= 5 of 8, and the two sets do not overlap | truth outside the 95% range in >= 3 of 8, or full overlap | killed: report M(<10") and the fast-star limit only |

## C. What is in the centre of omega Cen?

| # | theory | prediction if true | killed if |
|---|---|---|---|
| C1 | The bright-sample preference for M_BH 2.2-2.5e4 is really a preference for low M/L | new models at M/L 2.30-2.35 with M_BH < 1e3 come within 20 of kinematic chi2 4904 | the best of them is > 60 worse |
| C2 | Missing stars inside 100" (new density, +26%) stand in for dark mass | with the new density Delta moves towards the null by >= 20, and most of the 20 models fit no worse (within 20) | Delta moves by < 10, or > half the models fit worse by > 50 after the M/L rescaling |
| C3 | The dark mass is a point | same enclosed mass at 10": point beats the extended profile by >= 20 on real data, with the accepted statistic | extended beats point by >= 20 |
| C4 | The fast stars need a compact mass whatever the profile | the minimum mass stays > 5e3 in every model within 20 of the best | any such model binds all seven with no compact mass |

C1-C4 use real data and are read only after A1 and A2 are settled.

## Fresh review, 2026-12-22 (independent Opus agent, checked by me; written with only one of eight noisy A1 refits read)

What the review showed, and what I verified:

1. **Offset 0 is the wrong expectation.** Refitted models obey E[Delta] = -+signal + (p_null - p_IMBH), p = effective number of fitted parameters, and the two
   signals differ. Verified at fixed weights, with error blur: expected |Delta| 222 (IMBH true) and 144 (null true), so the unbiased midpoint is -39, not 0.
2. **The A1 noise-free limit checks plumbing only.** The true weights fit their own mock by construction. "Passed" does not support the theory.
3. **Mock and fit share the orbit library.** Every mock so far is easier to fit for its own model than real data could be.
4. **Not all signal is central.** Verified expected signal by radius (IMBH true / null true): < 30" 145 / 67; 30-100" 26 / 26; > 100" 52 / 52. Beyond 60"
   the dispersions differ by <= 0.04 km/s (dispersion alone gives ~5), so the ~65 there comes from histogram shape, possibly from orbit
   discreteness. (The review said most of the signal lies outside; with error blur, half to two thirds is inside 30".) The pair also differs in remnant mass, flattening and M/L.
5. **Kinematics alone is not what the solver minimises.** Total chi2, with realistic mass errors, must be reported next to it.

Changes. The original limits above stay as written and will be reported, but A1 and A2 no longer decide acceptance by "offset near 0".

| # | theory | prediction if true | killed if | then |
|---|---|---|---|---|
| A5 (now first) | Orbit discreteness does not matter | true potential, **independent** library, noise-free mock: kinematic chi2 < 20 | > 50, half the noise-free Delta (~100-126) | killed: Delta of a few tens to 100 between grid models is library noise; more orbits or library averaging first |
| A6 | The central signal survives on its own | independent libraries: Delta from R < 30" keeps its sign in all four noise-free cases and \|Delta\| >= 36 (3 sigma) | < 16 (2 sigma) for either truth | killed: no bulk M_BH claim |
| A7 | Density errors do not decide the answer | mass targets shifted from the old to the new density: total Delta moves by < 20 | sign of total Delta flips | killed: density and its errors must be fixed and marginalised first |
| A2 (restated) | Poisson bins are closer to the expectation | distance to the expected midpoint (noise-free Poisson refits) at least 10 smaller than for the full covariance | not smaller | keep veldist + full covariance |

- **How A5/A6 are done** (written before any run): both truth potentials get a new library with nE x nI2 x nI3 = 33 x 23 x 20 (15180 orbits) instead of
  30 x 25 x 20 (15000) and a new seed, which moves every energy shell but the end points; mass grid and prior stay. Four noise-free fits: both truths,
  own masses, both models with the new libraries. A6 reads the R < 30" HST chi2 of the same fits.
- **A5b (added 2026-12-22 after A5 failed for the IMBH truth; limits written before the run).** Two causes are possible: (i) our libraries have too few orbits, (ii) the mock itself is
  spiky, because the truth is a sum of a few thousand orbits, which the real cluster is not. Test: IMBH potential, library with twice the orbits (42 x 32 x 23 = 30912), same noise-free mock. Kinematic chi2
  < 65 (half): (i), use larger libraries. > 100: (ii), mocks must come from a smooth model instead. In between: both.
- **A4c (added 2026-12-22; limits written after seeing the IMBH half, before the null half).** Real data, IMBH potential, 30912 orbits: kinematic chi2 10977.7 -> 10590.2 (-387.5), so
  Grid v3 is far from converged in orbit number. The null potential gets the same double library. Theory: the *ranking* of the pair is robust. Delta(IMBH - null) was +147.6 (Grid v3) and
  +138.3 (33 x 23 x 20). Passed: within 20 of +138; killed: moves by > 40 (Grid v3 differences of this size are then not usable). The same null library is fitted to the noise-free IMBH mock for Delta at twice the orbits.
- **A6b (added 2026-12-22, limits written before the run).** Same four noise-free fits with the full-covariance statistic (expected Fisher matrix with error blur, at the truth pooled over 30
  neighbours) instead of independent bins. (i) Independent libraries: theory "the central signal suffices": HST |Delta| at R < 30" >= 36 for both truths; killed if < 16 for either. (ii) Same library: midpoint m0. Theory
  "the A1 lean comes from noise absorbed in the refit": m0 <= +25, i.e. at least half of +53 is not in the noise-free fits. Killed if m0 >= +40 (the lean is in the statistic itself).
- **A6b floor check (limits written before the run).** The two solved fits are evaluated again with h0 floors 1e-4 to 0.1 and with the exact expected Poisson deviance (no h0). The central signal stands if
  |Delta| at R < 30" stays >= 36 for every floor and for the exact deviance; it is a floor artefact if the exact deviance gives < 16.
- **A8 (added 2026-12-22, limits written before the run): the closest test to the real analysis.** Noisy mocks (all four), own masses, full covariance, **independent libraries**: Delta from HST at R < 30". Passed: right sign
  4/4 and the mean of each truth at |Delta| >= 36. Killed: a wrong sign, or either mean < 16. Reported next to it: total Delta.
- **A1b (radial split of the A1 fits, no new solves):** theory "the +53 lean comes from the outer field, where libraries are not converged": the R < 30" part of the midpoint is <= 20. Killed if it is >= 35.
- **A9 stray stars (added 2026-12-22, limits written before the run).** Expected Poisson Delta at R < 30" of the noise-free independent-library fits, with field stars (0.0070 arcsec^-2, the high estimate) and bad
  measurements (0.2%, 45 km/s) added to the data, and modelled with rates right or wrong by a factor 2. Passed: right sign and |Delta| >= 36 for right rates in both truths, right sign for all factor-2 errors. Killed: |Delta| < 16
  with the right rates, or a wrong sign for a factor 2. The current pipeline has no such component: its case (rates 0) is reported.
- **A10 point against extended mass (added 2026-12-22, limits written before the run).** All tests so far compare two models that also differ in remnants, flattening and M/L. Here only the size of the 3.86e4 Msun central mass
  changes: Plummer radius 0.01" (point), 2" (0.05 pc), 7.5" (0.20 pc); same total mass, independent library, noise-free IMBH mock. Statistic: expected Poisson Delta at R < 30" with stray stars at the right rates (as A9).
  Theory: "the central stars tell a black hole from a 0.2 pc dark cluster": point better than 7.5" by >= 36; killed if < 16. Second theory: "they cannot resolve 0.05 pc": point better than 2" by < 16; killed if >= 36.
  The mass is not refitted, so a pass is necessary but not sufficient: the next test then frees the cluster mass. The driver also fits the real data; those numbers are informative only (nothing else re-optimised).
- **A11 fast stars against cluster size (added 2026-12-22 after A10, limits written before the run).** Smallest central dark mass that binds the seven fast stars (-2 sum ln P = 9, stars at z = 0, stars + remnants of the two test
  models) as a function of its Plummer radius. Theory: "a 0.2 pc dark cluster cannot replace the black hole": the minimum added mass inside 10" for a = 7.5" is >= 4.5e4 Msun, the top of the planned grid range. Killed if <= 2.5e4,
  which the binned fits accept. A rough estimate by hand gives ~9e4, so a pass is expected; the size at which the mass crosses 4.5e4 is the real result. Reported also without A, C, and both.
- **A12 rival clusters (added 2026-12-22, limits written before the run).** Preparation (`faststar_size.py swap`): removing remnants does not help a wide cluster. With no remnants at all a 2" cluster still needs 7.0-7.4e4 Msun inside 10" to
  bind the seven fast stars, 4" 1.2e5; the IMBH model has 4.8e4 in total there. A 1" cluster (0.03 pc) needs 3.8-5.0e4, the same as the IMBH model, so binned stars can never exclude it. Rivals, IMBH mock, noise-free, independent
  library, everything else as the IMBH model: 2" with 6.9e4 Msun and remnants x 2.5 (same dark mass inside 100"), 4" with 1.44e5 and remnants x 0.5. Statistic as A10. Theory: "every cluster wide enough to be resolved and heavy
  enough to bind the fast stars is rejected by the binned stars": point better by >= 36 for both. Killed if < 16 for either: then clusters of that size stay allowed. M/L and flattening are not refitted, so a pass still needs a
  check with M/L free. True mass assumed 3.9e4; for a lighter one the rivals fit worse.
- **A13 stray stars in the noisy mocks (added 2026-12-22, limits written before the run).** A8 repeated with field stars (0.0070 arcsec^-2) and bad measurements (0.2%) replacing random mock stars at R < 30", and with both in the
  statistic (score, expected information). Same limits as A8: right sign 4/4 and both means >= 36 passes; a wrong sign or a mean < 16 kills. First a check at fixed weights (`straycheck`): modelled, Delta may differ from the clean value by at most 20
  per mock, and the rebuilt star rows must equal those of the pack. The fits run only if this holds. The version that ignores the stray stars is reported at fixed weights: it measures the bias of the current statistic.
- **How A7 is done** (written before any fit): the noise-free own-mass fits are repeated with the projected and intrinsic mass targets multiplied by new/old density
  (SEA refit / Grid v3 MGE, `mass_shift.py`); kinematics unchanged. Compared with the same fits without the shift, in total chi2 and in kinematic chi2.
- **Bonus check A4b (real data, only as library noise):** the new libraries are also fitted to the real data. The Grid v3 difference (IMBH - null = +147.6) should change by
  < 10 (theory A4); > 20 means single-library Delta values in Grid v3 carry noise that must be added to the errors.
- A3 and A4: more seeds than planned are needed (10 and 5 are too few to kill them reliably); A5 replaces A4.
- C2 is **on hold**: models tuned to the old density must be re-optimised first, so 20 frozen models would not decide it. A7 comes before it.
- B1 keeps its limits; its forecast (41) lies in the undecided zone. C1 will also report total chi2.

## Order (original)

A1 (running) -> A2 -> A3 and B1 -> A4, C1, C2 (new libraries) -> B2 -> C3, C4 on real data.

## Results

- **A1, first limit (2026-12-22): passed, but it only checks plumbing (see review).** Noise-free IMBH mock with its own masses: the true model reaches chi2 0.24 (kinematic 0.17, mass 0.07). The null model
  is worse by 103.5 (kinematic) and 165.9 (mass); before, with the real masses, the mass terms favoured the null by 65. Noisy mocks still running.
- **A4b (2026-12-22): passed, narrowly; one draw only.** Real data, same potentials, new libraries (33 x 23 x 20): kinematic chi2 IMBH 10977.7 -> 10867.2 (-110.5), null
  10830.1 -> 10728.9 (-101.2). Delta changes by -9.3 (limit 10), +147.6 -> +138.3. **But the absolute chi2 of both models drops by ~100 at an equal number of
  orbits (15180 against 15000)**: absolute chi2 is not converged in the start grid, so chi2 values from different start grids must never be mixed, and part of the misfit to the real data is
  the library.
- **A4c (2026-12-22): PASSED, with a drift.** Real data, 30912 orbits: IMBH 10590.2 (-387.5), null 10466.8 (-363.4). Delta = **+123.4**, 15 from +138 (limit 20). Series with library: +147.6 (15000),
  +138.3 (15180, other grid), +123.4 (30912): the ranking holds, the size falls by 24 in total. Absolute chi2 is not converged for either model.
- **A4c, mock half (2026-12-22; no limit had been set).** Noise-free IMBH mock, 30912 orbits: true model 89.2, null 133.6, Delta kin **-44.3** (total -42.6), against -49.4 (-53.2) with 15180 orbits. Twice the orbits lower both misfits by ~42-47
  and leave Delta almost unchanged: the common part of the library noise cancels in this pair.
- **A10 (2026-12-22, 22:02 UTC): KILLED for 0.20 pc; second theory confirmed for 0.05 pc.** IMBH mock, noise-free, independent libraries, expected Poisson Delta (point - extended, same 3.86e4 Msun) at R < 30" with stray stars at the
  right rates: 7.5" **-9.5 +- 7.6** (limit 16; -6 to -12 for wrong rates, -19 +- 16 without stray stars), 2" **-0.3 +- 2.1**. **The binned central stars cannot tell a black hole from a dark cluster of up to 0.2 pc with the same mass.**
  The binned fit can measure central dark mass only. Weights were fitted with the quadratic form (kinematic 86.7 point, 87.7 for 2", 121.4 for 7.5"); a Poisson refit can lower the 7.5" value further by more than the
  point value, so the verdict is safe. Compactness must come from the seven fast stars, taken one by one.
- **A11 (2026-12-22): PASSED with all seven stars, and it rests on A and C.** Minimum added dark mass inside 10" (1e4 Msun; -2 sum ln P = 9, z = 0; ranges over the two test potentials):

  | Plummer radius | all 7, AvdM10 centre | all 7, Goold+26 lowest-mass centre | without C | without A and C |
  |---|---|---|---|---|
  | point | 2.6-2.8 | 1.2-1.3 | 0.5-1.2 | 0.2-0.4 |
  | 1" (0.03 pc) | 3.9-4.1 | 3.2-3.4 | 2.4-2.7 | 0.3-0.6 |
  | 2" (0.05 pc) | 6.2-6.6 | 5.8-6.2 | 4.5-4.9 | 0.5-0.9 |
  | 7.5" (0.20 pc) | **11.8-12.5** | **11.7-12.4** | 9.0-9.8 | **1.0-1.7** |

  A 0.2 pc cluster needs ~1.2e5 Msun inside 10" (limit 4.5e4). The mass crosses 4.5e4 at a = 1.2-1.5" (0.03-0.04 pc) with all seven, at ~2" without C; dropping A alone changes nothing. **Without both A and C the theory is killed (1.0-1.7e4 <= 2.5e4).**
  Not covered: 4.5e4 is the top of the planned grid, not a measured upper limit from the binned stars; stars and remnants were not refitted; stars may be unbound or non-members. First run failed (the table holds 12 stars and the root
  search went to 1e7 Msun, where the line-of-sight integral is too coarse); fixed before any mass was printed.
- **A10, real-data side product (informative, nothing re-optimised, current HST statistic, all radii):** kinematic chi2 with the same start grid: point 10867.2, 2" 10848.9, 7.5" 10800.9, null model 10728.9. The less
  concentrated the central mass, the better the fit; the same lean as in all real-data fits so far, with a wrong density and unmodelled stray stars.
- **B8 result (2026-12-23, 10:24 UTC): KILLED as written; part of it is a fault of the test itself.** Midpoint / coverage of the IMBH truth / of the null truth at F814W < 19.5:
  floor 1e-4: +0.5 +- 0.5 (noise-free -1.0) / 90% / 99%; floor 3e-3: +5.9 +- 0.4 (noise-free +1.2) / **80%** / 100%. Limit for a kill: 88%.
  - Floor 1e-4 shows no lean of the midpoint: +0.5, not +14.5. So most of the offset is not a property of the statistic with fixed weights.
  - Floor 3e-3 was judged unfairly: the likelihood assumes 0.3% stray stars, the new samples had none. That pulls the answer away from a black hole.
  - Check: 3 of 4 old samples repeat within 0.1, the fourth gives 28.5 instead of 28.4 (marked FAILED). Probable reason: I sped up the faint stars of whole apertures, the old code only those at R < 30".
- **B16, new test and its limits (2026-12-23, written before any library or real-data fit; after an independent Opus review): which physical case supplies the mass the stars need inside 20"?**
  Expected total mass inside 20" (stars ~0.2e4 in all): (i) CMC remnants at their own mass with their own ~4.9e4 black hole **5.5-5.9e4**; (ii-a) flat core without a black hole, Plummer 92", 2.7e5: **~0.5e4**; (ii-b) tighter core, 60", 4e5: ~1.5e4; the present null 2.9e4.
  *Models:* the six compact and six cored ones that exist, plus nine new ones: (i), (ii-a), (ii-b), each at M/L 2.2, 2.35, 2.5; then a second start grid for the best M/L of each (3). Shape of the null model. The remnant mass of (i) is NOT free: at x4-6.5 it would be the old family again.
  *Statistic:* as B9-B15 (exact likelihood, HST R < 30", F814W < 19.5, eta fitted, stray stars modelled, both floors); F814W < 18.5 as a check. R > 30" is reported, not judged.
  *Mock first:* truth = cored, no black hole, other start grid, fitted with the twelve existing models. All truths so far hold >= 2.9e4 inside 20", so recovery of a small mass is untested. *Passes* if the misfit at the true 20" mass rises by <= 1, *killed* at >= 4. The real data are not read with this statistic before the mock is judged. If the true mass lies outside the line of models, add the models needed to bracket it before judging.
  *Real data:* D = misfit minus the lowest of all models, best M/L, worst of both floors and both start grids. A case is **kept at D <= 5, killed at D >= 16**, else undecided; also undecided if the two start grids differ by more than 5. If both (i) and (ii) are killed, the assumed remnant profiles are wrong.
  *Prediction:* (ii-a) killed, (ii-b) killed or undecided, (i) kept or undecided; best mass inside 20" 3.5-5.5e4.
  *What it can show:* that central dark mass is needed beyond a flat remnant core, **not** that it is a black hole. The present null may survive. "Unphysical" is too strong for it: a remnant subsystem without a black hole can be steep outside a small core. Call it "not self-consistent". To settle it: simulations without a black hole and >= 1e5 Msun of stellar black holes; the null needs 4.5% of the remnant mass inside 0.27 pc and 9% inside 0.53 pc.
- **B16, first library results on the real data (2026-12-23, 21:14 UTC; old statistic, all sets, informative; the accepted statistic has not been read):**
  - Flat core of 80", 2.6e5, **no black hole** (mock truth, Grid v3 start grid): 10943.8, against 10830.1 for the null model on the same grid. The 92", 3.1e5 core without a black hole gave 11298 (other start grid, ~100 lower in level). So most of its misfit came from too much dark mass far out, not from the missing black hole. **The "preferred black hole of ~4.8e4 with cored remnants" in the B15 entry is therefore not a measurement of the centre:** in that family the remnant mass falls as the black hole grows.
  - CMC remnants at their own mass with 4.9e4: 26573 / 18859 / 14105 at M/L 2.2 / 2.35 / 2.5, still falling steeply. The M/L values chosen for case (i) are too low, because it has six times less remnant mass than the null. **Amendment before any reading of the accepted statistic: case (i) also gets M/L 2.65, 2.8, 2.95.** Rule for all cases: the lowest misfit in M/L must not lie at the end of the range.
  - Those three (22:40 UTC): 11791.5 / 11492.2 / 12888.0 at M/L 2.65 / 2.8 / 2.95; parabola: lowest ~11400 at M/L 2.75, inside the range. Old statistic, all radii: ~670 worse than the null on its own grid (10729) and ~530 worse than the 92" core (~10874). Case (i) has only 4.7e4 of remnants, so this mostly says that more dark mass is needed farther out; it is no verdict on the centre.
- **B16, flat-core libraries (2026-12-23, 21:40 UTC; old statistic, informative):**
  - (ii-a) 92", 2.7e5, no black hole: 13193.7 / 11139.3 / 11118.1 at M/L 2.2 / 2.35 / 2.5; parabola: lowest ~10874 at M/L 2.43. This equals the best cored model WITH a black hole of B15 (10858 at 5.5e4). With the right mass far out, the old statistic shows no need for a black hole in the cored family either.
  - (ii-b) 60", 4e5: 14601 / 17469 / 21785, lowest at the end of the range (parabola: ~13010 near M/L 1.98). This case was set too heavy (2.5e5 inside 100", the null has 1.24e5) and is excluded by the stars far out.
  - **Second amendment, again before any reading of the accepted statistic** (`A5B=13`, tree a5_lib14): (ii-a) at M/L 2.43; (ii-b) at 1.9 and 2.05; new case **(ii-c) 60", 1.97e5** (dark mass inside 100" of the null, ~0.8e4 in all inside 20") at M/L 2.35, 2.45, 2.55. Limits unchanged.
  - Those six (Dec 24, 00:20 UTC): (ii-a) at M/L 2.43 **10899.4**; (ii-b) 14278.0 / 13434.1 at 1.9 / 2.05 (parabola with 2.2: ~13430 near 2.04, excluded); (ii-c) 11674.5 / 10763.1 / **10743.2** at 2.35 / 2.45 / 2.55 (parabola: ~10640 at 2.50). A lighter 60" core WITHOUT a black hole thus about equals the null (10729) in the old statistic, on the same start grid.
  - **Third amendment, before any reading of the accepted statistic** (`A5B=14, 15`, trees a5_lib15, a5_lib16): (ii-c) at M/L 2.5 and 2.65, because its lowest computed value lies at the end of the range; (i) at M/L 2.75, its parabola minimum. Limits unchanged.
  - Result of the third amendment (Dec 24, 01:00 UTC): (ii-c) **10658.3** at M/L 2.5 and 11487.6 at 2.65, so its minimum is bracketed. In the old statistic this core without a black hole is 71 better than the null (10728.9) on the same start grid.
- **B16 mock: PASSED (2026-12-24, 01:01 UTC; 12 of 12 fits converged).** Truth: flat core of 80", 2.6e5, no black hole, 0.53e4 inside 20" in all. The misfit at the true 20" mass rises by **0.4** (F814W < 19.5; 0.2 at < 18.5), limit 1.
  - Range (Delta < 5) of the cored family 0.46-1.27e4; its lower end is the end of the line, so only the upper side counts. Black hole: best none, < 0.84e4 (Delta < 5).
  - The compact family fits this truth worse by **17.5-17.9** (< 18.5: 10.2-10.5) and cannot go below 2.9e4. So the statistic tells a flat core without a black hole from the present null, unlike the two families WITH free black hole (B15: difference < 2).
- **B16, how the real data are read (written 2026-12-24, before any refit or reading):**
  - Every model is refitted to the observed data (`resolve_linked.py real`): full covariance, stars at F814W < 18.5 everywhere plus 18.5-19.5 at R < 30" with their extra speed in the model, real mass targets, stray share 3e-3 in the solver terms. Then the exact likelihood of the observed stars at R < 30" (`real_scan.py`).
  - *Checks first:* the scorer must repeat the four noisy mocks of B8 to 0.1; the refit path with the pack's own errors must repeat the library kinchi2 to 1 for a compact and a cored model. **Both passed (02:08 UTC):** -8.81, -6.92, +28.41, +45.37 against -8.8, -6.9, 28.4, 45.4; kinchi2 10728.876 (null) and 11298.138 (cored, no black hole) as in the libraries. No observed star at R < 30" lies outside the velocity grid.
  - *M/L of a case* is the one with the lowest misfit to ALL data (kinchi2 of the refit), because 30" of core stars must not choose an M/L that the rest excludes. D at the M/L preferred by the core alone is reported too; if the two verdicts differ, the case is undecided.
  - Models: 6 compact, 6 cored, (i) at 2.65-2.95 (4), (ii-a) at 2.35, 2.43, 2.5, (ii-b) at 1.9, 2.05, 2.2, (ii-c) at 2.45, 2.5, 2.55, 2.65. Limits as before: kept D <= 5, killed D >= 16. The second start grid follows for each case at its best M/L.
  - *Prediction for (ii-c):* undecided or killed (0.8e4 inside 20").
  - **Scope, written before any reading (review of 2026-12-24):** every model here uses the old stellar density, and the same density for the mass and for the observed stars. Bright stars are more concentrated (~14% in projection at the centre). A rough isotropic estimate says that ignoring this makes the central mass too LOW by ~0.5-1e4, as much as the cases differ. So a verdict of B16 holds for this density only until that is tested (doc 25, round 1).
  - **Fourth amendment (02:50 UTC, before any refit is read; from the review of 2026-12-24): new case (ii-d), Plummer 40", 1.5e5 Msun, no black hole**, M/L 2.4, 2.5, 2.6 (`A5B=16`, tree a5_lib17). Published models without a black hole hold 1.35-1.65e5 Msun of stellar black holes, and one quoted inner mass plus a scaling relation suggest ~35-55" for the size, smaller than our 60" and 92" cores. So killing those two would not kill "no black hole". About 1.5e4 inside 20" in all. Limits and M/L rule as for the other cases. *Prediction:* kept or undecided.
- **Corrections to B11, B14 and B15 (2026-12-23, found by the review):**
  - The lower error of the 20" mass (-30%) is **not measured**: 2.9e4 is the end of the line of models. From B11 only the upper side (+40%) counts.
  - With cored remnants the Delta < 5 range for the null truth is ~1.0 to 3.9e4 inside 20" (true 2.9e4), **-60 / +35%**. The "17%" is only the shift of the best value.
  - B14 shows that the method follows the mass between 4.6e4 and 5.8e4, for CMC-shaped truths only.
  - The gaps of +129 and +147 against cored remnants are not evidence yet: the dark mass is matched at 100" only and differs by ~30% at 300".
- **B14 result (2026-12-23, 20:31 UTC): PASSED. The binned stars follow the total mass inside 20".** Two new truths, 12 fits, all converged, build checks exact. HST R < 30", F814W < 19.5, two floors:

  | truth | true mass inside 20" | best | Delta < 5 range | rise at the truth (pass <= 1) | true M_BH | best M_BH | rise at the true M_BH |
  |---|---|---|---|---|---|---|---|
  | offmid | 4.57e4 | 5.0e4 (+9 to +11%) | 3.6 to 6.6-6.7e4 | **0.4-0.5** | 1.04e4 | 2.8-2.9e4 | **4.8** |
  | offbig | 5.79e4 | 5.9e4 (+1%) | 4.4-4.5 to 7.4-7.5e4 | **0.0** | 3.5e4 | 4.0e4 | 0.3 |

  - The order is kept, so the method follows the mass; at F814W < 18.5 the rises are 0.6-0.7 and 0.1. The prediction (within 10%) holds.
  - The black hole mass of offmid comes out 1.8e4 too high (predicted ~1e4), and its true value is rejected by 4.8. This is above the kill limit of 4 used in B9 for other truths. **From the binned stars, quote the mass inside 20" and not M_BH.**
  - Limits of the test: all truths of B11 and B14 use the CMC remnant shape at other masses and sizes. A cored shape moves the 20" mass by another ~17% (B15).
- **Origin of the "cmc5e3" template (user, 2026-12-23; paper read through a fetch agent): the CMC run HAS a black hole of ~5e4 Msun.** The user names the omega Cen paper of González Prieto, Rodriguez & Cabrera (arXiv:2507.06316) and a 47,000 Msun black hole. The paper has two best-fit runs: seed 500 Msun, final ~4.7e4; seed 5000 Msun, final ~5.1e4. The file name (5e3) points to the second, so the final mass may be 5.1e4 instead of 4.7e4; to be confirmed. The file itself holds only the remnants (total 4.68e4, by chance a similar number).
  - The paper fits a black-hole cusp of slope ~2 inside 1 pc around the central black hole, and has no run without one. Doc 03 ("IMBH-free") was wrong.
  - *Consequence:* our "null model" takes the remnant cusp that formed around a ~5e4 black hole, removes that black hole, and multiplies the remnants by 6.5 (3.0e5 Msun, in the paper's run 4.7e4). It is a mathematical worst case for hiding a black hole, **not a physical model without one**.
  - The B15 verdict stands as arithmetic (the two cases cannot be told apart in the centre). What changes is its meaning: "a false black hole with cored remnants" holds only if such a cusp can exist without a black hole.
  - Physically matched pairs are: CMC cusp near its own mass WITH ~5e4; remnants from a model without a black hole (cored, phaseflow-limepy) WITHOUT one. On the real data, neither has been fitted with M/L, remnant mass and shape free. **B16 should compare these two pairs**, limits before the run.
- **B15 result (2026-12-23, 19:43 UTC): PASSED. The binned stars cannot tell "compact remnants, no black hole" from "cored remnants plus a 2e4 black hole".** Null truth (CMC remnants, no black hole), six cored fits, all converged; HST R < 30", F814W < 19.5, floors 1e-4 / 3e-3:
  - Best cored minus best compact misfit: **+1.9 / +1.7** (pass <= 4). F814W < 18.5: +1.1 / +1.0.
  - The cored family returns a **false black hole of 2.0e4** (Delta < 5: 0.65 to 3.5-3.6e4; prediction 1-2.5e4) and, within that family, rejects "no black hole" by 11.4, about 3.4 sigma. A detection claimed with a cored profile can therefore be false.
  - Total mass inside r, cored / compact (compact here = the truth): 3" 2.0e4 / 0.11e4; 10" 2.0-2.1e4 / 1.4e4; 20" 2.4e4 / 2.9e4 (-16 to -18%, just outside the predicted 15%); 30" 3.2e4 / 4.5e4 (-29%). So the 20" mass of B11 carries another ~17% from the remnant profile, and 30" is worse.
  - *Farther out they differ (informative, old statistic, M/L and shape of the cored family not refitted):* lowest kinematic chi2 of all sets 231.8 (cored, 3.86e4) against 84.7 (compact), a gap of +147; HST 30-300" 148 against 61. The real data show +129 with the same sign. This would favour compact remnants if it survives a refit of M/L, remnant mass and shape. That is the next test to define (B16), limits first.
  - *3.86e4 truth (21:12 UTC, six more fits, all converged; informative):* best cored minus best compact +0.7 (F814W < 18.5: +0.5). The cored family returns **5.3-5.4e4** (Delta < 5: 3.6 to 7.1-7.2e4; predicted 4.5-5.5e4), 1.5e4 too high, and rejects the true mass by 3.7-3.9. The compact family returns 3.3-3.4e4. Total mass inside 20": 5.7e4 cored, 5.4e4 compact, true ~5.8e4: right in both families. In both truths cored remnants add 1.5-2.0e4 to the black hole.
- **B15, new test and its limits (2026-12-23, written before the library is built): how much of the black hole does the CMC remnant profile hide?** (User question 2026-12-23.) The innermost Gaussian of the CMC template (3.4", 5% of its mass) becomes a lump of ~1.6e4 Msun, 5.0" = 0.13 pc wide, at the scale of the fits (x 6.5 in mass, x 1.45 in size). It makes nearly all of the 1.4e4 Msun inside 10" of the null model.
  So the "no black hole" model is not free of central mass. A cored profile (phaseflow-limepy without black hole, Plummer 92", not final) has ~0.05e4 there.
  Six models: stars, shape and M/L of the null model, Plummer remnants of 92", black hole 0.02, 1.5, 2.7, 3.86, 5.5, 7.5e4, dark mass inside 100" always that of the null model (`A5B=8`, tree a5_lib9). 12 noise-free fits (mode asiownJ, `run_a8.sh cored`) to the two CMC truths, null and 3.86e4; read with `enclosed.py cored`.
  *Theory:* the binned stars cannot tell "compact remnants, no black hole" from "cored remnants plus a black hole". *Judged for the null truth*, HST R < 30", F814W < 19.5, both floors, on best cored minus best compact misfit: *passes* if <= 4, *killed* if >= 9 (then the binned stars can test the remnant profile). Else undecided.
  *Prediction:* passes; the cored family returns a false black hole of 1 to 2.5e4 for the null truth and 4.5 to 5.5e4 for the 3.86e4 truth, with the same total mass inside 20" as the compact family within 15%.
  - After a pass the paper gives the black hole mass per remnant profile, CMC being the conservative case, and the choice needs outside knowledge (phaseflow-limepy, cluster simulations).
  - Also written out, informative only: kinematic chi2 of the real data for the six models with the start grid of a5_lib (null model there: 10728.9). M/L and shape are not refitted for the cored family, so a worse value says little.
  - *Real data, informative (library ready 2026-12-23, 17:17 UTC, all six converged):* kinematic chi2 of the cored family for black holes of 0.02 / 1.5 / 2.7 / 3.86 / 5.5 / 7.5e4: 11298.1 / 11079.9 / 10947.4 / 10870.6 / **10858.4** / 11024.8, lowest near 4.8e4 (parabola through the last three).
    The compact family rises from 10728.9 at 0.02e4 to 10985.0 at 7.5e4. So the preferred black hole on the real data moves from none to ~4.8e4 with the remnant profile alone. The best cored model is worse than the best compact one by 129, but its M/L and shape are not refitted, and this is the old statistic with all magnitudes: no verdict on the profile.
  - Answered 2026-12-23: the CMC run contains a ~5e4 Msun black hole (entry above), so the template must not serve as a physical case without one.
- **B11 result (2026-12-23, 15:39 UTC): PASSED; at 20" and 30", not closer in.** Total mass inside r (Msun), F814W < 19.5, two floors:

  | r | offlo: true, best, Delta < 5 range, rise | offhi: true, best, Delta < 5 range, rise |
  |---|---|---|
  | 3" (0.08 pc) | 0.26e4, 1.5-1.6e4, 0.1 to 3.8e4, **3.1-3.2** | 2.0e4, 1.6e4, 0.1 to 3.3e4, 0.3 |
  | 5" (0.13 pc) | 0.77e4, 1.8-1.9e4, 0.4 to 4.0e4, 2.0-2.1 | 2.1e4, 1.8e4, 0.4 to 3.5e4, 0.2 |
  | 10" (0.27 pc) | 1.9e4, 2.7-2.8e4, 1.4 to 4.7e4, 1.4-1.6 | 2.8e4, 2.7e4, 1.4 to 4.3e4, 0.0 |
  | 15" (0.40 pc) | 2.7e4, 3.4-3.5e4, 2.2 to 5.2e4, 1.1-1.3 | 3.6e4, 3.4e4, 2.2 to 4.8e4, 0.1 |
  | **20" (0.53 pc)** | 3.7e4, 4.0-4.1e4, 2.9 to 5.7e4, **0.2-0.4** | 4.3e4, 4.0e4, 2.9 to 5.3e4, **0.3** |
  | 30" (0.80 pc) | 5.6e4, 5.4-5.5e4, 4.5 to 6.9e4, 0.1-0.2 | 5.5e4, 5.4e4, 4.5 to 6.6e4, 0.0 |

  - The binned stars measure the mass inside ~20", to about -30 / +40% (2 sigma; corrected 2026-12-23: the -30% is the end of the line of models, not a measured limit). The prediction (10-20") holds at its outer edge.
  - Inside 3" they give **only an upper limit**, 3.3-3.8e4; the lower ends are the end of the line of models, so no lower limit exists.
  - Both truths have nearly the same mass at 20-30" and return the same best value. This is therefore not yet a test that the method follows the mass: B14.
- **B13 result (2026-12-23, 15:38 UTC): PASSED for 1" and 2", UNDECIDED for 7.5".** Dark clusters that bind all seven fast stars, lifetime = 300 half-mass relaxation times:

  | Plummer radius | total mass | central density (Msun/pc3) | 1.0 Msun objects | 1.4 Msun | 10 Msun | 20 Msun |
  |---|---|---|---|---|---|---|
  | 1" (0.027 pc) | 3.3-4.2e4 | 4-5e8 | 88-97 Myr | 66-72 | 12-13 | 7-8 |
  | 2" (0.053 pc) | 6.2-7.0e4 | 1e8 | 318-334 Myr | 236-248 | 43-45 | 24-25 |
  | 7.5" (0.20 pc) | 2.3-2.4e5 | 7e6 | **3.9-4.0 Gyr** | 2.9 Gyr | 0.50-0.51 Gyr | 0.28 Gyr |

  - The 7.5" cluster is undecided only for white dwarfs and neutron stars. It needs 1.2e5 Msun inside 10", far above the top of the range the binned mocks allow (4.7e4), so it is not a way out.
  - The Grid v3 models hold 300 to 2200 Msun of remnants inside 3" (0.08 pc), at most ~100 inside 1". A cluster that replaces the black hole needs 2.8-4.0e4 inside 3" (1" and 2" clusters): **13 to 130 times more**. This compares with one assumed remnant template, not with independent theory.
  - Formula for an isolated cluster; see the literature entry below.
- **B12 result (2026-12-23, 15:43 UTC): both cases side by side** (`figs/b12_two_cases.pdf`, `enclosed.py cases`, `plot_cases.py`). Ordinary remnants of the null model plus the lowest central mass that binds all seven fast stars (AvdM10 centre; the Goold+26 lowest-mass centre halves the black hole mass, not the cluster masses):

  | centre | added mass | mass inside 1" / 3" / 10" / 20" | escape speed at 1" / 3" (km/s) | isotropic dispersion at 1" / 3" / 10" (km/s) |
  |---|---|---|---|---|
  | ordinary remnants only | 0 | 40 / 900 / 1.4e4 / 2.9e4 | 73 / 72 | 19.4 / 19.3 / 19.0 |
  | black hole | 2.7e4 | 2.7 / 2.8 / 4.1 / 5.6e4 | 118 / 90 | 22.8 / 21.8 / 20.6 |
  | cluster 0.03 pc | 4.1e4 | 1.4 / 3.6 / 5.4 / 6.9e4 | 121 / 97 | 24.0 / 22.9 / 21.3 |
  | cluster 0.05 pc | 6.8e4 | 0.6 / 4.0 / 7.8 / 9.6e4 | 123 / 106 | 25.8 / 24.8 / 22.7 |
  | cluster 0.20 pc | 2.4e5 | 0.06 / 1.3 / 13.5 / 22e4 | 124 / 121 | 31.5 / 31.1 / 28.9 |

  - If all seven stars are bound, the mass inside 3" (0.08 pc) is at least ~2.7e4 (AvdM10) or ~1.3e4 (Goold+26 lowest-mass centre; 1.8e4 at the real HB26 centre, doc 25) for a black hole, 2.8-4.0e4 for a 0.03-0.05 pc cluster, for either centre. Ordinary remnants give ~0.1e4 there.
  - The wider the cluster, the more mass it needs and the hotter the centre. The 0.03 pc cluster differs from the black hole by only ~1 km/s, so the binned stars cannot separate them.
  - Spherical, isotropic, remnants not refitted: an illustration, not a fit.
- **How realistic is a tight remnant cluster? Literature (2026-12-23, by a subagent from arXiv texts; numbers to be checked against the papers before they are cited).**
  - *Against:* evaporation takes ~300 relaxation times and core collapse ~16 for an isolated cluster (Maoz 1998, astro-ph/9710309), i.e. under 0.35 Gyr for 0.03-0.05 pc (B13). Black holes in a star cluster should form a subsystem of parsec size, set by the host (Breen & Heggie 2013, 1304.3401; rough scaling half-mass radius 1.2-1.9 pc for omega Cen, our scaling).
  - Published fits agree on a wide component: 1.4-1.65e5 Msun in black holes (Zocchi+ 2019, Baumgardt+ 2019); an extended dark component of 2-3e5 Msun with Plummer radius 1.5-2.2 pc (Banares-Hernandez+, 2408.00939). That is 7 to 80 times larger than the clusters needed here (0.03-0.20 pc).
  - *For:* no paper was found that computes the survival of such a cluster **inside** omega Cen. The host deepens the potential and exchanges energy, so "it evaporates" is too simple: the likely outcome is collapse and re-expansion to parsecs. Black holes may also merge.
  - A black hole and a remnant population can coexist in some models (Gonzalez Prieto+ 2025, 2507.06316); small N-body runs find that a massive black hole ejects most of them (Leigh+ 2014, 1407.4459).
  - **Working statement for the paper:** the binned stars alone do not separate the two. If the fast stars are bound, the alternative to a black hole is >= 3e4 Msun of remnants within ~0.05 pc, 13 to 130 times more than our remnant models hold there, on a relaxation time under 2 Myr. Possible in principle, not expected.
- **B14, new test and its limits (2026-12-23, written before any truth is built): confirmation of B11 with other masses.** Two further Grid v3 truths, by rule: kinematic chi2 within 60 of the best of their M_BH class, and M_BH farthest from the line at equal mass inside 20" (among the three lowest and three highest listed per class by `enclosed.py pick`):
  offmid = orblib_026_000/ml02.46 (M_BH 1.04e4, 4.57e4 inside 20"; the line has this at 2.25e4) and offbig = orblib_024_005/ml02.52 (3.5e4, 5.79e4; line 3.87e4). 12 noise-free fits as B9.
  *Theory:* the mass inside 20" is returned right and follows the truth. *Passes* if the rise at the true total mass inside 20" is <= 1 for both truths and floors (F814W < 19.5), and the best values keep the order offmid < offbig. *Killed* if a rise is >= 4 or the order is reversed. Else undecided.
  *Prediction:* right within 10%; the best M_BH of offmid is too high by ~1e4.
- **B9 result (2026-12-23, 15:35 UTC): UNDECIDED, at the edge of a kill.** All 12 fits converged; histogram check passed. F814W < 19.5, floor 1e-4 / 3e-3:

  | truth | true M_BH | best M_BH | rise at the true mass (pass <= 1, kill >= 4) | Delta < 5 range | dark mass inside 10": true, best, range |
  |---|---|---|---|---|---|
  | offlo | 418 | 1.45e4 / 1.56e4 | **3.9 / 3.9** | 0 to 3.5e4 / 3.7e4 | 1.90e4, 2.7-2.8e4, 1.4 to 4.5-4.7e4 |
  | offhi | 2.0e4 | 1.50e4 / 1.47e4 | 0.4 / 0.4 | 0 to 3.2e4 | 2.74e4, 2.7e4, 1.4 to 4.2e4 |

  F814W < 18.5: best 1.9-2.0e4 / 1.4-1.5e4, rise 3.5 / 0.3.
  - **Concentrated remnants look like a black hole of ~1.5e4** when the model does not allow for them: nearly 2 sigma, three times the predicted bias (+1.4 to +1.5e4, predicted +0.5e4). For offhi the prediction holds (-0.5e4).
  - The dark mass inside 10" is not simply what the line returns either: right for offhi, 40-46% too high for offlo (inside its range). Which radius is measured best is B11.
  - The lower ends of the ranges are the end of the line of models (M_BH 165), not a measured lower limit.
  - As fixed before the run, the shift goes into the error: a black hole mass from the binned stars alone carries -1.5e4 / +0.5e4 from the unknown remnants. Best misfit 2-4 for both truths, so the fit quality does not reveal the wrong remnants.
- **User decision (2026-12-23):** Paper 1 may say that the binned stars alone cannot tell a black hole from a dense cluster of remnants. It must then give (1) the mass enclosed in a very small central region, (2) what both cases look like, (3) how realistic such a tight cluster of remnants is. B11 to B13 are for this.
- **B11, new test and its limits (2026-12-23, written before the run; the B9 numbers above are known).** *Theory:* there is one radius at which the binned stars return the true enclosed mass, whatever the split between black hole and remnants. No new fits: the 12 B9 fits, read as mass inside r (stars + remnants + black hole, and dark only), r = 1 to 50" (`enclosed.py mass`).
  *Passes* if one r <= 30" has a rise <= 1 at the true mass for both truths, both floors, F814W < 19.5, in total mass. *Killed* if at every r <= 30" one of the truths has >= 4. Else undecided. A radius counts only if the mass inside it grows steadily along the line and contains the truth.
  *Prediction:* it lies at 10-20", so "very small" cannot come from the binned stars. Two truths choose the radius, so a pass must be confirmed with two further truths before it is used on real data.
- **B12, both cases side by side (2026-12-23; a description, no limit).** Enclosed mass and escape velocity against radius for (a) a black hole plus ordinary remnants and (b) no black hole and a dark cluster, each at the lowest mass that binds the fast stars (A11), against the B11 mass of the binned stars.
- **B13, new test and its limits (2026-12-23, written before the run).** *Theory:* a dark cluster small and heavy enough to bind all seven fast stars cannot survive. Clusters of A11 (Plummer 1", 2", 7.5" with their minimum masses), half-mass relaxation time of Spitzer, evaporation after 300 relaxation times (the slow end of the usual range), one object mass, age 12 Gyr (`enclosed.py survive`).
  *Passes* for a size if the lifetime is < 1.2 Gyr (a tenth of the age) for stellar black holes (10 and 20 Msun) and for neutron stars and heavy white dwarfs (1.0 and 1.4 Msun). *Killed* for a size if it is > 12 Gyr for any of them. Hand estimate: 1" about 20 Myr (10 Msun) and 130 Myr (1 Msun), so a pass is expected there; 7.5" with white dwarfs about 3 Gyr, undecided.
  - Limits of the argument: the formula is for an isolated cluster. Inside omega Cen objects that leave stay in the core, and stars exchange energy with it; the published work on black hole subsystems must be checked before the paper uses this. Also reported: how much remnant mass the models hold inside the same radii.
- **B10 result (2026-12-23, 12:34 UTC): PASSED.** All 8 fits converged. Exact Delta of the same stars, HST R < 30", F814W < 19.5 (floor 1e-4 / 3e-3):

  | mock | refitted | weights fixed at the truths | shift |
  |---|---|---|---|
  | imbh_s0 | -15.9 / -11.1 | -8.8 / -4.8 | -7.1 / -6.3 |
  | imbh_s1 | -7.7 / +1.6 | -6.9 / +1.7 | -0.7 / -0.2 |
  | null_s0 | +39.4 / +40.2 | +28.5 / +29.3 | +10.8 / +10.9 |
  | null_s1 | +45.3 / +45.9 | +45.0 / +45.4 | +0.4 / +0.5 |
  | **mean** | | | **+0.9 +- 3.7 / +1.2 +- 3.6** (limit 6) |

  Half the separation of the truths grows from 22.3 / 19.4 to 27.1 / 23.9 (at least half had to stay). F814W < 18.5, no limit: mean shift +3.2 +- 2.6 / +3.4 +- 2.5, half separation 12.4 / 9.8 to 15.2 / 12.3.
  - Refitting lowers -2 ln L by 23-49 for either model (the weights follow the noise), but by about the same amount for both, so Delta stays.
  - The single shifts scatter by ~7, so a refit adds noise to one data set although it adds no bias. The Delta < 5 range of B8b (fixed weights) may therefore be somewhat too narrow for a real fit; four mocks and two masses cannot measure that.
  - imbh_s1 at floor 3e-3 prefers no black hole by 1.6, before and after the refit: this star sample is unlucky (B8b).
- **B9, new test and its limits (2026-12-23, written before any truth is built; replaces B2).** *Theory:* the line of models of B7 returns the right black hole mass even if the remnants of the truth lie far off that line.
  Two solved Grid v3 models serve as truths, chosen by rule: kinematic chi2 within 60 of the best model of their class, and central remnant density (mscale / rscale^3) farthest from the line at the same M_BH (`off_line.py`):

  | truth | model | M_BH | central remnant density against the line | remnants inside 10" | total dark inside 10" | the line has this total at M_BH |
  |---|---|---|---|---|---|---|
  | offlo | orblib_026_010/ml02.44 | 418 | 2.7 x | 1.85e4 | 1.90e4 | 0.57e4 |
  | offhi | orblib_020_003/ml02.39 | 2.0e4 | 0.36 x | 0.74e4 | 2.74e4 | 1.52e4 |

  Noise-free, own masses, the six existing independent libraries of the line, 12 fits (`run_a8.sh off`), exact likelihood, HST R < 30", eta fitted. The fit reads D(M) along the line; Delta < 5 is the 2 sigma range of B8b.
  *Prediction:* the line returns the total dark mass inside ~10", so the best mass is wrong by about +0.5e4 (offlo) and -0.5e4 (offhi), well inside the error (+-0.9e4).
  *Judged at F814W < 19.5, both floors.* *Passes* if the rise at the true mass is <= 1 for both truths (bias under 1 sigma). *Killed* if it is >= 4 for either (2 sigma). Else undecided: the shift is added to the error bar. Reported without a limit: < 18.5, and the dark mass inside 10".
  - Check first: the captured histograms must repeat the Grid v3 kinchi2 within 0.05.
  - After a kill, remnants and M/L must be free in the fit, or only the dark mass inside 10" is reported.
  - Covers remnants, shape and M/L inside the range of Grid v3 (inner scale 1.0 to 2.25), not a wrong density or a dark cluster (A10).
- **B10, new test and its limits (2026-12-23, written before the run; replaces B5).** *Theory:* refitting the orbit weights to noisy data does not move Delta systematically. The 8 fits planned for B5 (`run_a8.sh eta imbh|null`: four old noisy mocks, faint stars sped up, F814W < 18.5 everywhere and 18.5-19.5 at R < 30", independent libraries, 0 and 3.86e4).
  The exact Delta after the refit is compared with the exact Delta at fixed weights **for the same stars** (`mock_scan.py refit`), so most star noise and the unlucky draw cancel.
  *Judged at F814W < 19.5, R < 30", both floors.* *Passes* if the mean shift of the four is within 6 and the refit keeps at least half of the separation of the truths (fixed: +-22). *Killed* if the mean shift is >= 12, or the mean Delta of either truth has the wrong sign. Else undecided: then the other four masses are fitted too.
  Expected 0 +- 3 to 5 (scaled from A8, where the four shifts were +6, +20, -2, -19 with all stars). Only converged fits count.
  - After a pass, the B8b ranges are used as they are. After a kill, the ranges must be calibrated with refitted mocks.
- **B8b result (2026-12-23, 10:35 UTC): UNDECIDED, for a small and measured reason; the offset itself is explained.** 1000 new samples per truth, R < 30", weights fixed, both floors:

  | | F814W < 18.5 | < 19.5 | limit |
  |---|---|---|---|
  | midpoint minus noise-free value | +0.6, +0.7 | +1.4, +1.6 | pass <= 2 |
  | Delta < 4 covers 3.86e4 | 93% | **91%** | pass >= 92, kill <= 88 |
  | Delta < 4 covers no black hole | 98-99% | 99% | pass >= 92 |
  | Delta that covers 95.4% (IMBH truth) | 4.7-5.1 | 5.0-5.1 | 4 in theory |
  | best mass for a true 3.86e4 (median, 68%) | 3.5 (2.3-4.7)e4 | 3.3-3.4 (2.5-4.2)e4 | |
  | IMBH truth: no black hole rejected at Delta > 4 / > 9 | 92-95% / 68-78% | 99% / 91-95% | |
  | null truth: 2.7e4 rejected at Delta > 4 / > 9 | 81-84% / 38-44% | 97-98% / 81-87% | |

  - **The +14.5 offset of the four old mocks is bad luck, not a fault:** `t4.draw` with the old seed gives the old stars exactly, 200 further samples drawn that way agree with the new ones (largest difference 2.7 errors), and the mean midpoint is +0.4 to +2.8. The old four lie 2.5 sigma from that; null_s1 is beyond 99% of all samples. A1b, A8 and A13 share these stars.
  - Coverage is a little low and the best mass 12% low because the libraries are independent of the truth (orbit noise). As fixed before the run, the intervals are widened: **use Delta < 5 for 2 sigma** at 3.86e4 (Delta < 11.6 for 3 sigma, poorly measured with 1000 samples).
  - Checks passed (old samples repeat within 0.1). Weights are fixed: what refitting does is B10.
- **B8b (2026-12-23, written before the run).** Same theory and limits as B8 (midpoint within 2 and coverage >= 92% for both truths and both floors pass; > 5 or <= 88% kill), with these changes: stray stars drawn at the assumed rate, faint stars sped up only at R < 30", 1000 samples per truth.
  - Checks: the four old samples repeat within 0.1; `t4.draw` with the old seed gives the old stars exactly; 200 samples drawn with the old procedure agree in mean Delta with the new ones within 3 errors (else the old mocks have a fault).
  - Coverage may stay a little below 95% because the libraries are independent of the truth (orbit noise). If it lands between 88 and 92% with 1000 samples, it stays undecided and the intervals are widened to reach 95%.
- **B8, new test and its limits (2026-12-23, written before the run; after a fresh Opus review of B7).** The offset is already there with the weights fixed at the truths: the four noisy mocks give -8.8, -6.9, +28.4, +45.4 (F814W < 19.5, exact), midpoint +14.5 against a noise-free -1, about 3 sigma (+-5). A1b, A8 and A13 use the same four star samples, so they are one piece of evidence, not three.
  *Theory:* the offset is an accident of these four samples. 200 new samples per truth, R < 30", faint stars sped up as in B5, scored with the exact likelihood of the six masses of B7, weights fixed, no fits (`mock_scan.py`, `run_relinked.sh mockscan`).
  *Judged at F814W < 19.5, both floors.* *Passes* if the midpoint is within 2 of the noise-free value (expected +-0.5) and Delta < 4 covers the true mass in >= 92% of the samples for both truths (expected 95 +- 1.5%). *Killed* if the midpoint is off by > 5 or either coverage is <= 88%. Else undecided: 800 more samples. Reported without a limit: F814W < 18.5.
  - Check first: the four old samples must repeat the values above within 0.1.
  - After a pass, the mass ranges of B7 hold for fixed weights and star noise. After a kill, the mocks or the statistic have a fault, and no further fits run until it is found.
  - Next in either case but not yet built: B9 = truths off the line of models (replaces B2), B10 = does refitting noisy data shift Delta for the same stars (replaces B5).
- **B7 result (2026-12-23, 10:15 UTC): PASSED.** All 8 fits converged. Null truth, F814W < 19.5: 3 sigma upper limit **2.1-2.2e4** (limit for a pass: 2.6e4). Expected D(M), HST R < 30", eta fitted, range over the two floors:

  | truth | stars | 0.02e4 | 1.5e4 | 2.7e4 | 3.86e4 | 5.5e4 | 7.5e4 | 2 sigma range | 3 sigma range |
  |---|---|---|---|---|---|---|---|---|---|
  | null | < 18.5 | 0 | 3.1-3.3 | 7.1-7.7 | 12.6-13.5 | 20.2-21.6 | 30.1-32.2 | < 1.7-1.8e4 | < 3.0-3.1e4 |
  | null | < 19.5 | 0 | 5.4-5.8 | 12.6-13.5 | 22.0-23.5 | 36.1-38.6 | 55.3-58.9 | < 1.25-1.3e4 | < 2.1-2.2e4 |
  | IMBH | < 18.5 | 13.3-16.6 | 4.0-4.8 | 0.6-0.7 | 0 | 1.8-2.0 | 6.6-7.2 | 1.5-1.7 to 6.4-6.6e4 | 0.6-0.9e4 to > 7.5e4 |
  | IMBH | < 19.5 | 19.6-25.4 | 5.6-7.1 | 0.3-0.5 | 0 | 3.0-3.3 | 12.3-13.4 | 1.75-1.9 to 5.7-5.8e4 | 1.05-1.3 to 6.8-6.9e4 |

  Checks passed: D rises away from the true mass on both sides in all 8 cases; 0 against 3.86e4 repeats the B1/B4 correction (19.6-25.4 and 22.0-23.5).
  - Without a black hole, 2.7e4 Msun (the all-seven fast-star minimum) would be rejected at 3.5-3.7 sigma (< 19.5) but only 2.7-2.8 sigma (< 18.5). **Corrected 10:25 UTC:** this holds for the AvdM10 centre only. With the Goold+26 lowest-mass centre all seven stars need just 1.2-1.3e4 (A11 table; first written here as "without one star", wrong), which lies at the 2 sigma limit and is not testable this way. Without star C the minimum is 0.5-1.2e4.
  - With a 3.86e4 black hole the binned stars give a mass good to about a factor 2 (2 sigma), and cannot tell 2.7e4 from 3.9e4.
  - Star noise only, one line of models. The +17 midpoint offset of A8/A13 is mostly bad luck of four star samples (B8b).
- **B7, new test and its limits (2026-12-23, written before any library is built).** *Theory:* without a black hole, the binned stars would exclude the point mass that all seven fast stars need (2.6-2.8e4, A11). So the two kinds of evidence can contradict each other, and agreement would mean something.
  Four more models, 1.5, 2.7, 5.5 and 7.5e4 Msun, on the straight line through the null and the IMBH model (remnants, shape and M/L move with the mass, so the remnants partly make up for the black hole), each fitted noise-free to both truths (`a5_library.py` A5B=7, mode asiownH, `mass_scan.py`).
  D(M) = expected rise of -2 ln L (exact likelihood, HST R < 30", eta fitted, floor 1e-4 and 3e-3); D = 4 and 9 are the expected 2 and 3 sigma limits.
  *Passes* if the 3 sigma upper limit for the null truth at F814W < 19.5 is <= 2.6e4 for both floors. *Killed* if the 2 sigma limit is > 2.8e4 for either. Else undecided. Reported without a limit: the same for < 18.5, and the 2 and 3 sigma range for the IMBH truth.
  - Checks: D must rise away from the true mass on both sides (else orbit noise dominates and no limit is quoted); 0 against 3.9e4 must repeat the table of the B1/B4 correction (within 2).
  - A forecast, not a measurement: one line of models, so other changes of the potential can weaken it; no stray stars, no density error.
- **Correction of the sigma values (2026-12-23, 07:40 UTC).** All "sigma" values of a gap D in this file and in doc 23 were computed as sqrt(D) / 2. That is the chance that Delta gets the wrong *sign*. How strongly typical data reject the wrong model is **sqrt(D)**: Delta has mean -D or +D and scatter 2 sqrt(D), so typical data lie 2D / (2 sqrt(D)) = sqrt(D) from
  the wrong model's expectation. The limits 16 and 36 therefore demanded 4 and 6 sigma of rejection (2 and 3 sigma of sign). The verdicts stay, because the limits were fixed in units of D before the runs, but "2-3 sigma" understates the binned stars: gaps of 12-18 (< 18.5) and 20-25 (< 19.5) mean **3.4-4.3 and 4.4-5.0 sigma of expected rejection** of the wrong one of the two test models.
  This holds for star noise alone and for this one pair of models. Errors of the model (offset +17 in the A8 and A13 mocks, wrong density, other potentials) are not included and are of the same size as the gaps.
- **B6 result (2026-12-23, 07:12 UTC): KILLED.** Finer pixels and the full velocity range add 2-13% to the signal of the 7 central apertures (limit: 1.2 kills, 1.5 passes). Expected gap for the right model, exact likelihood, stray stars included, no extra speed of faint stars:

  | truth | stars | 7 apertures, 5" pixels, +-83 km/s | fine bins, +-83 | fine bins, +-148 | factor | R < 30" with the fine core |
  |---|---|---|---|---|---|---|
  | IMBH | < 18.5 | 12.9 | 13.7 | 13.9 | 1.08 | 16.8 |
  | IMBH | < 19.5 | 27.0 | 29.5 | 30.0 | 1.11 | 36.0 |
  | IMBH | all | 50.3 | 55.6 | 56.9 | 1.13 | 68.5 |
  | null | < 18.5 | 8.1 | 8.2 | 8.3 | 1.02 | 12.4 |
  | null | < 19.5 | 16.9 | 17.5 | 17.7 | 1.05 | 26.3 |
  | null | all | 31.3 | 32.5 | 33.0 | 1.05 | 49.4 |

  Check passed (shared apertures identical to 4 decimals); misfit of the right model by orbit noise <= 0.8 (null truth). The first readout crashed (the audit code did not know the fine set); the libraries were not affected.
  The tail (+-83 to +-148 km/s) adds only 0.1-1.3: these fits put very few stars there, because the weights are set by the slow stars. So the fast stars are not an extension of the binned test. They constrain the potential through the escape speed (A11), and how many are expected depends on how the innermost orbits are filled.
  **Conclusion: 5" apertures are good enough, and binned HST stars stay at 2-3 sigma (sqrt(D) / 2; see the correction above) for 3.9e4 against 0.** The search for more signal in the binned stars stops here.
- **B6, new test and its limits (2026-12-23, written before any library is built).** *Theory:* the 5" pixels and the +-83 km/s velocity range hide much of the black hole signal. The A8 pair is integrated again with the fine central set of doc 11 (0.5" pixels, 23 bins inside ~16", +-148 km/s), on the start grid of the fits
  and on that of Grid v3 (`a5_library.py` A5B=5, 6: 4 libraries). The already fitted weights are put on it (`core_scan.py`), so truth and fit are the same as before and only the resolution changes. Exact likelihood, field stars and bad measurements included, same stars in both versions.
  *Passes* if the fine set raises the expected gap of the 7 central apertures by a factor >= 1.5 for both truths **and** F814W < 19.5 then reaches >= 36 at R < 30". *Killed* if the factor is < 1.2 for both. Else undecided.
  - Check first: on the 1399 shared apertures the new libraries must give the old histograms (largest cell difference < 0.03).
  - Fixed weights: a refit can absorb part of the gain, so a pass must be confirmed with refits. No extra speed of faint stars (costs ~1/3 at 19.5, see the correction below).
- **Correction to B1 and B4 (2026-12-23, 05:56 UTC): their gaps were about twice too large.** They use the noise-free quadratic statistic with the information taken at the truth, and nearly empty cells of the orbit histograms carry huge weight there (the same flaw as in A6b).
  The exact likelihood (`run_relinked.sh etacheck exact`; same models, weights fixed, HST R < 30", flat floor 1e-4 to 3e-3 added) gives:

  | stars | IMBH truth | null truth | expected |
  |---|---|---|---|
  | F814W < 18.5, eta fixed | 14.5-18.2 | 11.7-12.6 | 1.7-2.1 sigma |
  | < 19.5, eta fitted | 19.6-25.4 | 22.0-23.5 | 2.2-2.5 sigma |
  | < 20, eta fitted | 23.4-30.3 | 25.2-27.1 | 2.4-2.8 sigma |
  | all, eta fitted | 33.7-43.5 | 33.8-36.5 | 2.9-3.3 sigma |

  - **B1: KILLED by a small margin** (sum 26-31, limit 32): bright stars alone cannot separate the two models at 2 sigma.
  - **B4: pass withdrawn, UNDECIDED** (19.5 gives 20-25; limits: 36 passes, the bright-star value kills). Fainter stars add signal, but not enough for 3 sigma.
  - A10 (dark clusters look like a black hole) only gets stronger. A12 used the exact likelihood already. A8 and A13 are measured on noisy mocks and stand, but for all stars without equipartition. The shifts of B3 use the same quadratic form and are probably too large as well; not rechecked.
- **B5: check passed, fits NOT run (2026-12-23).** Weights fixed at the truths, eta fitted: Delta at R < 30" -11.8, -10.6 (IMBH truth), +36.8, +57.1 (null truth), right sign 4/4; right model's eta shift -0.042, -0.041, -0.050, -0.044 (injected -0.05), so eta is recovered.
  But the exact likelihood expects only 20-25 per truth, so a mean of 36 is out of reach for any statistic on these stars. Exact values on the same mocks (floor 1e-4): -8.8, -6.9, +28.4, +45.4.
- **B5, new test and its limits (2026-12-23, written before the run).** *Theory:* with real noise, sped-up faint stars and refitted orbits, the R < 30" test still picks the right model. The four noisy A8 mocks are reused; every star's true velocity is multiplied by (m/m_ref)^-eta
  before the errors are added. The model assumes the linear eta(R) of doc 20, while the mocks have eta lower by 0.05 at R < 30" (one prior sigma), so the fit must find that shift. Stars: F814W < 18.5 everywhere, 18.5-19.5 added at R < 30" (`eta_groups.py`).
  Independent libraries, own masses; weights are solved, eta is refitted, weights are solved again (`etaownB`, `eta2ownB`).
  - *Check first, weights fixed at the truths:* right sign in 4/4 and the right model's fitted shift within 0.1 of -0.05. The fits run only if this holds.
  - *Passes* if the right model wins at R < 30" (eta fitted, prior included) in 4/4 and by >= 36 on average for each truth. *Killed* if the sign is wrong in 2 or more, or either mean is < 16.
  - Limits: the expansion point h0 still comes from the all-magnitude veldist fits of the unchanged mocks; mass law identical in mock and model; no stray stars; M/L fixed.
- **B4 result (2026-12-23, 05:40 UTC): PASSED.** Right model better at HST R < 30" with eta fitted (prior 0.05), range over both eta profiles; sigma = sqrt(gap) / 2:

  | stars | IMBH truth | null truth | expected | no prior on eta |
  |---|---|---|---|---|
  | F814W < 18.5 | 26.9-27.8 | 29.9-31.0 | 2.6-2.8 sigma | 15.8-17.3 |
  | **< 19.5** | **49.8-55.9** | **50.2-55.3** | **3.5-3.7 sigma** | 43.6-48.8 |
  | < 20 | 60.4-71.3 | 60.7-69.3 | 3.9-4.2 sigma | 56.6-66.6 |
  | all | 90.9-122.9 | 90.9-115.8 | 4.8-5.5 sigma | 89.9-121.1 |

  The magnitude groups measure eta themselves, so even without the prior 19.5 passes. To mimic the other model, eta must move by ~0.1, two to three times its error, in opposite directions for the two truths.
  Limits of this result: weights fixed (no refit), M/L fixed, noise-free, one model pair, and the same power law in mass is used for mock and model; doc 20 (T6) found that a single power law does not describe all 611k stars. This speaks for stopping at 19.5-20.
  Next, B5: noisy mocks with faint stars sped up, refitted with the grouped statistic.
- **B4, new test and its limits (2026-12-23, written before the run).** *Theory:* fainter stars add usable signal at R < 30" if their extra speed is part of the model. Stars are split by magnitude, each group is compared with the model histogram widened by its own
  factors, and the shift of eta at R < 30" is fitted with a prior of 0.05 (`run_relinked.sh equip eta`). Noise-free, fixed weights, M/L fixed, expected information. *Passes* if at F814W < 19.5 the right model wins by >= 36 for both truths and both eta profiles;
  *killed* if any stays below the bright-star result (27.9 IMBH truth, 38.8 null truth), i.e. eta eats the gain.
- **B1 (2026-12-23, 05:25 UTC): UNDECIDED, close to passing.** F814W < 18.5, refitted, HST R < 30": right model better by **27.9** (IMBH truth) and **38.8** (null truth), sum 66.7 (72 passes, < 32 kills): 2.6 and 3.1 sigma expected. All data, kinematic: 36.1 and 59.5. All four converged.
- **B3 result (2026-12-23, 05:01 UTC): PASSED for F814W < 18.5, UNDECIDED for 19.5 and 20, KILLED for all stars.** Shift of HST Delta at R < 30" (mean factor divided out; IMBH truth / null truth), always towards a black hole except for the flat profile with all stars:

  | stars | eta linear fit | eta flat 0.035 | without dividing out the mean (linear fit) |
  |---|---|---|---|
  | F814W < 18.5 | -2.8 / -2.6 | -0.2 / -0.3 | -5.2 / -4.8 |
  | < 19.5 | -18.4 / -17.3 | -1.2 / -1.4 | -36.7 / -34.1 |
  | < 20 | -33.0 / -31.0 | -2.1 / -2.5 | -66.6 / -62.1 |
  | all | -68.1 / -66.7 | +7.9 / +4.1 | -204 / -192 |

  With all stars the hotter faint stars can fake about two thirds of a 3.9e4 black hole signal. A deeper cut is usable only if eta(R) is part of the model: at 19.5 the answer depends on eta inside 30", known to +-0.03-0.05.
  This is the direct justification of the 18.5 cut for the black hole test. A8 and A13 used all magnitudes with mocks that have no equipartition, so their power (108 + 121) is not available on real data as it stands.
- **B3, new test and its limits (2026-12-23, written before the run).** *Theory:* the hotter faint stars (sigma ~ m^-eta, doc 20) do not decide the black hole at R < 30", so a deeper cut is safe there. Noise-free truths widened star by star with eta(R),
  solved models with fixed weights (`equip_scan.py`); two eta profiles: the linear fit (0.14 at 16") and the flat 0.035 measured inside ~20". Judged after dividing out the mean factor of the sample (a free M/L absorbs it).
  *Passes for a cut* if the HST Delta at R < 30" shifts by < 10 for both truths and both profiles; *killed* if > 36 for any. Fixed weights: a refit can only absorb more.
- **B1, how it is done (2026-12-23, written before the run).** Noise-free mocks, own masses, full covariance, independent libraries as in A6b/A8, but the expected information uses only the stars at F814W < 18.5 (`asiownG`, `run_a8.sh bright`).
  Judged at HST R < 30" (the accepted region) with the committed limits: sum of the two gaps (right model better, both truths) >= 72 passes, < 32 kills. All stars give 108 + 121 = 229 there (A6b fits). `brightscan` repeats the count for other cuts with the weights fixed.
- **C2 density, final (2026-12-23, 03:47 UTC): UNDECIDED.** With M/L 2.10-2.50 every minimum is inside the range. Best kinematic chi2 (total chi2):

  | density | IMBH model | null model |
  |---|---|---|
  | current | 4854.0 (5095.1) at M/L 2.33 | 4828.9 (5007.3) at 2.26 |
  | new | 4934.5 (5272.1) at 2.26 | 4869.3 (5052.6) at 2.20 |
  | new - current | +80.5 | +40.4 |

  Prediction (<= -90 for both) failed; +90 for both not reached. The new density is never better and is slightly worse at R < 30" (null 58 against 52). **The current density stays the baseline, the new one is carried as a systematic.**
  Shape and remnants were held at values tuned to the current density, which favours it. IMBH minus null at the best M/L: +25 (current), +65 (new), kinematic: no preference for a black hole with either density.
- **C2 and C1, first run (2026-12-23, 03:07 UTC).** Best kinematic chi2 over M/L 2.30-2.50, real bright-star data:

  | density | IMBH model | null model |
  |---|---|---|
  | current | 4856.2 at M/L 2.32 | 4846.4 at 2.30 (edge) |
  | new | 4952.2 at 2.30 (edge) | 4978.0 at 2.30 (edge) |

  - **C1 PASSED.** The null model at M/L 2.30 reaches 4846.4, 58 below the best of the 160 old models (4904, black hole 2.5e4). Total chi2: 5024.2 against 5098.6 for the IMBH model. The bright-star preference for a black hole was a preference for low M/L.
  - **C2, Delta: KILLED.** HST R < 30", mean over M/L: +2.3 (current) and +5.8 (new), a shift of 3.4 (< 10). The missing stars do not stand in for central dark mass. Note that both are close to zero: with the production statistic
    and the bright pack, the real centre does not separate the two models at all.
  - **Density: not judged yet.** Three of four minima lie at the lower M/L edge. M/L 2.10 and 2.20 are added for all four (tree `c2b`), limits unchanged. At equal M/L the new density is worse by 92-377, and by 9-24 at R < 30".
- **C2 and C1, design and limits (2026-12-23, written before any library is built).** C2 is taken off hold in a form that re-optimises M/L: the IMBH and the null model of A8, each at M/L 2.30, 2.40, 2.50, with the
  new density (SEA refit, G < 19) and the current one, on the same start grid, real data with the bright-star pack (F814W < 18.5): 12 libraries (`bright_tracer/c2_density.py`, `run_c2.sh`). Shape, remnants and black hole stay fixed.
  Fits use the production statistic, because this pack has no neighbour covariance yet; Delta is therefore informative, not a verdict on the black hole.
  - **Density.** Best kinematic chi2 over M/L, new minus current. *Prediction:* <= -90 for both models, with HST 100-300" better in both. *Killed:* >= +90 for both. Else undecided, and both densities are carried as a systematic.
    This replaces the "within 20 / 50" fit limits of C2: an independent library alone left 89 in A5b, so smaller differences mean nothing.
  - **Delta** (C2, limits kept): HST R < 30", mean over the three M/L, moves towards the null by >= 20; killed if it moves by < 10.
  - **C1** (limits kept): the null model, current density, at its best M/L comes within 20 of 4904; killed if > 60 worse. Reference for the same models at their Grid v3 M/L (2.52, 2.45): 5184.0 and 5134.5. Total chi2 is reported too.
- **A13 (2026-12-23, 02:08 UTC): PASSED.** Stray stars in the noisy mocks and in the statistic, refitted, independent libraries, all eight converged. HST R < 30": **-52.0, -26.5** (IMBH true, mean -39.3) and **+62.6, +80.9** (null true, mean +71.8):
  right sign 4/4, both means >= 36; changes against A8 <= 5.3. Midpoint +16. All data, kinematic: -48.7, -0.3, +117.0, +155.0. Rates in mocks and model are equal here; wrong rates were tested only in A9.
- **A12 (2026-12-23): UNDECIDED for 2", no result for 4".** 2" rival (6.9e4 Msun), repeated and converged: point better by **16.7 +- 7.8** at R < 30" with stray stars at the right rates (limits 16 / 36; 15.0-19.3 for wrong rates; kinematic, all data:
  267.9 against 86.7, mostly beyond 30" and therefore not used). So 1.5 times the dark mass inside 10" costs only ~2 sigma: the orbits adapt. **Expected exclusion of a 0.05 pc cluster that binds the fast stars: ~2 sigma, not enough for a claim.**
  4" rival (1.44e5 Msun): not converged with any of four step sizes, no number used; the Gram matrix is kept (`gram/own_asi_A_imbh_prod_riv4.P.npy`, 17 GB).
- **A13, check at fixed weights (2026-12-22): PASSED.** 24-29 stray stars per mock inside the grid (4-6 field, 19-24 bad); rebuilt rows equal the pack. HST Delta at R < 30", clean / modelled / ignored: -60.3 / -58.5 / -63.6, -46.9 / -45.9 / -51.8,
  +69.8 / +63.7 / +60.4, +98.5 / +99.0 / +96.5. Modelling moves Delta by <= 6. **Ignoring them shifts the veldist-based statistic by only -2 to -9 (mean -5) towards the IMBH**, not by the ~27 of the pure Poisson form (A9): the pooled veldist
  reference has no empty cells, so single stray stars weigh little. The eight fits are started.
- **A12, first run: NOT CONVERGED, no verdict.** Both rival fits stopped with gaps of 3e7 and 1e9 (they had started before the solver retry was added); values not used (-18.6 for 2", -435 for 4", seen by me). Both repeated from the
  same libraries. Real-data side product (informative, all radii, current statistic, same start grid): 2" rival 10988.8, 4" rival 11396.1, point 10867.2, null model 10728.9.
- **A8 (2026-12-22, 23:43 UTC): PASSED.** Noisy mocks, independent libraries, full covariance, HST R < 30": **-54.4, -26.9** (IMBH true, mean -40.7) and **+67.9, +80.0** (null true, mean +74.0): right sign 4/4, both means >= 36. All eight fits
  converged. Midpoint +17, as with shared libraries (A1b). All data, kinematic: -51.0, -0.6, +122.6, +154.3 (midpoint +56); with mass -52.3, -8.8, +228.4, +266.8. **The central statistic is accepted for this model pair; the all-data Delta is not.**
  Limits of this result: two seeds per truth, one model pair, no stray stars in mocks or model, all magnitudes, true density known.
- **A8, fourth mock (null true, seed 1):** the first null-model fit did not converge (gap 1e8, the solver cycled); repeated with 1000 orbits per step, gap 1e-14. Its unconverged value (+73.3) was not used. Unconverged fits now stop with an error.
- **A8, third mock (IMBH true, seed 1):** R < 30" **-26.9**, right sign; total kinematic only -0.6: the field beyond 30" cancels the central signal.
- **A8, first of four mocks (IMBH true, seed 0):** HST R < 30" **-54.4** (shared library: -50.3), total kinematic -51.0, with mass -52.3. Right sign; verdict only when all four are in.
- **A8, second mock (null true, seed 0):** HST R < 30" **+67.9** (shared library: +63.1), total kinematic +122.6 (shared: +186.8), with mass +228.4. Right sign. Independent orbits lower the outer-field part, not the central one.
- **A6b (ii) (2026-12-22): PASSED, narrowly.** Same library, full covariance, noise-free: Delta kin -172.7 (IMBH true) and +217.6 (null true), midpoint m0 = **+22.4** (limit 25). R < 30": -109.2 / +119.4, midpoint +5. So ~22 of the A1 lean
  of +53 is in the noise-free statistic and ~31 (+- 11) appears when noisy data are refitted.
- **A1b (2026-12-22): PASSED, narrowly.** A1 fits (noisy, shared library), HST R < 30": -50.3, -26.6 (IMBH true), +63.1, +83.4 (null true): 4/4 right, gap 112, midpoint **+17** (limit 20; star noise on it
  ~8). The other ~36 of the +53 lean comes from R > 30" and the other data sets. Two sigma from zero, so a small central lean is not excluded. The IMBH-true central signal is only 38 on average with noisy veldist-based
  terms, against 60-120 noise-free. Possible cause, not tested: the pooled veldist reference gives the few fast stars less weight.
- **A5b (2026-12-22): in between (89.2; limits 65 / 100): both causes.** Twice the orbits reduce the misfit of the true potential from 130.9 to 89.2 (total 388.5 -> 206.0). HST < 30": 0.8; 100-300": 69.5. The centre
  is converged; the outer part is not, and the mock is itself partly spiky. Outer-field chi2 differences below ~100 must not be interpreted.
- **A9 (2026-12-22): PASSED, if stray stars are modelled.** R < 30": 10145 stars, 18.5 field stars and 20.3 bad measurements expected. Expected Poisson Delta with its star noise: right rates **-61.8 +- 18.2** (IMBH true) and
  **+47.7 +- 12.7** (null true), 3.4 and 3.8 sigma; rates wrong by a factor 2 either way: -52 to -70 and +45 to +51. **Without a stray-star component (Poisson form; the size of the shift in the current veldist statistic is not measured): -116 +- 35 and +22 +- 22: both shift towards the
  IMBH by ~26-28**, and the null truth is only 1 sigma. The final HST statistic therefore needs a field + bad-measurement component. (Clean data here give -88, not -118: this script limits the model to >= 1e-12, the
  floor check to 1e-300; only cells the null model cannot reach differ.) Not covered: weights are not refitted, and the 0.2% rate was calibrated at 30-60", not in the crowded centre.
- **A6b floor check, null truth (2026-12-22): PASSED, but the +121 is too high.** Exact Poisson deviance at R < 30": **+50.6** (+51 to +52 with stray stars in the models); quadratic form with floors 1e-4 to 0.1: +284, +121, +65,
  +39. The quadratic form with an almost empty reference exaggerates tail cells. **Numbers to quote (exact deviance): IMBH true -118 (-60 to -73 with stray stars), null true +51.** The gain over independent bins (23-24) is a
  factor 2-5, not 5. The exact form is the reference from here on.
- **A6b (i) complete (2026-12-22): PASSED for both truths.** Noise-free, full covariance, independent libraries, HST R < 30": **-108.2** (IMBH true) and **+121.0** (null true), limit 36; midpoint +6. All data:
  -137.2 / +182.2 kinematic, -142 / +296 with mass; midpoint +22 kinematic. The true model misfits by 1.7 and 1.4 at R < 30", by 87 and 85 in all data. Floor check of the null truth running.
- A6b (i), first half, IMBH truth: Noise-free, full covariance, independent library: HST R < 30" Q = 1.7 (IMBH) against 109.9 (null), **Delta = -108** (limit 36; independent bins gave
  -23). 80 of it lies at R < 10". Total kinematic Delta -137.2, with mass -142.2; the true model misfits by 86.7. Caution: part of the < 10" signal comes from cells the null model leaves
  empty, whose weight depends on the 0.1% flat floor in h0; the floor must be varied before this number is used.
- **A6b floor check, IMBH truth (2026-12-22): PASSED, but the size depends on how empty cells are treated.** HST Delta at R < 30" (weights solved with floor 1e-3): floor 1e-4 -158, 1e-3 -108, 0.01 -65,
  0.1 -37; exact Poisson deviance without h0 **-118.5** (< 10": -89.8; 10-30": -28.8). If the models carry a flat fraction of 1e-4 or 1e-3 of stray stars: -73 and -60. The 10-30" part is stable (-22 to -29);
  the < 10" part (519 stars at R < 5", 455 at 5-10") rests on a few stars at velocities the null model cannot reach, so it depends on field-star contamination. Quote 60-120, not one number.
- **A1 (2026-12-22, 18:52 UTC): KILLED.** Own-mass mocks, full covariance, all converged: kinematic Delta -93.2, -79.5 (IMBH true), +186.8, +198.3 (null true): gap 279, offset **+53**
  (limit 37; +57 with the real masses). The mixed masses did not cause the lean. They did cause the wrong mass terms: with mass Delta is now -267, -256, +448, +466, 4/4 right (before +4, +14, +259, +269).
  The noise-free midpoint (independent bins) is +15 and the fixed-weight midpoint of this statistic +13, so ~40 is added when noisy data are refitted; candidate: the null library absorbs more
  noise (p_null > p_IMBH). A6b measures it.
- **A5, A6, A7 complete (2026-12-22, 18:44 UTC).** Noise-free mocks, own masses, independent-bin errors; Delta = chi2(IMBH) - chi2(null):

  | fit | IMBH true: chi2 of true model | Delta kin / total | null true: chi2 of true model | Delta kin / total |
  |---|---|---|---|---|
  | same library | 0.2 | -103.5 / -269.4 | 0.2 | +132.8 / +388.7 |
  | independent library | **130.9** | -49.4 / -53.2 | **125.4** | +79.4 / +183.1 |
  | same library, new-density targets | 4427 | -135.8 / -230.8 | 4306 | +109.3 / +510.6 |

  - **A5 KILLED** for both truths (limit 50). Orbit discreteness matters; the kinematic signal falls to 48-60% once truth and fit do not share orbits.
  - **A6 UNDECIDED.** HST, R < 30", independent library: Delta = -23.0 (IMBH true) and +24.0 (null true), right sign in both, ~2.4 sigma each (limits 16 / 36). The true model misfits by only
    2.1 and 1.6 there; 90.8 and 86.1 of its misfit lies at 100-300".
  - **A7 UNDECIDED, no flip.** The preferred model never changes, but total Delta moves by 39 and 122 (prediction < 20). The true model then misfits the kinematics by ~4400, so the density has
    to be fixed before any fit whose chi2 is to be interpreted.
- **A5 (first half, IMBH truth): KILLED.** True potential, independent library, noise-free: kinematic chi2 **130.9** (limit 50), total 388.5; with the
  library that made the mock it was 0.17 / 0.24. Delta falls from -103.5 to **-49.4** (kinematic) and from -269 to **-53** (total). The misfit is not central: HST < 30" 2.1,
  30-100" 11.8, 100-300" 90.8, > 300" 10.1. All earlier mock Delta values (same library for truth and fit) are therefore too optimistic.
- **A6, IMBH truth: right sign, undecided size.** HST at R < 30": 2.1 (IMBH) against 25.1 (null), Delta = -23.0 (limits 16 / 36), independent-bin errors. Null truth still running.
- **A7, IMBH truth: sign kept.** Targets shifted to the new density: total Delta -230.8 (was -269.4, moves by 39), kinematic -135.8 (was -103.5). But both models then misfit by
  4400-4600 in kinematics: DYNAMITE divides each aperture histogram by the target mass, so a wrong density enters the kinematics directly. Null truth still running.
- **A2 design check (2026-12-22): 1% background failed.** Gap 268, midpoint +50.5 against 314 / +2. Reason, computed at fixed weights: with a fraction eps of flat background in
  the models but not in the mocks, the expected midpoint is -39 (eps 0), -13 (1e-4), -2 (1e-3), +37 (1e-2). On the four mocks: 1e-3 gives 296 / +15.7 (fails the
  offset limit), **1e-4 gives 306 / +6.8 (passes)**. eps = 1e-4 was chosen after seeing these numbers. The first 1% refit was stopped unread. **A2 refits (~24 fits) on hold until A5-A7 are judged.**
  At eps 0, ~50 of the 222 expected for a true IMBH comes from cells that the null model leaves (almost) empty: candidate for orbit discreteness, decided by A5.
- A2 design check as committed (fixed weights, before the refits): 1% flat background keeps empty cells finite. Accepted if gap and offset stay within 10% of the gap
  and 10 of the offset of the pure Poisson form (314 / +2).

(added below as they come, with date and verdict)
