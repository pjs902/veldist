# 22-C. Audit: model grid and inference (2026-12-21)

Recomputed from `all_models.ecsv` (372 models), `compare_t4.json`, `decoupled_sbh` and `test_X`. dchi2 = kinchi2 minus the grid minimum.

**Bottom line.** Bulk data measure central mass, about 1.5e4 Msun inside 10", not whether it is a point. Do not launch Grid v5 yet.

## Findings, most consequential first

**1. The chi2 is biased against the IMBH. "Pipeline cannot recover an IMBH" is only half right.**
Test 4, fixed pair (39k minus 165 Msun), HST+MUSE only:

| pack | dchi2 |
|---|---|
| IMBH mocks | +13.8, +31.3 |
| null mocks | +84.7, +86.9 |
| real | +118.9 |

- The true IMBH model loses on its own mocks. If the signal is symmetric, bias is about +54 and signal about +/-32.
- The mocks still separate the cases, and the real all-magnitude pack is null-like.
- Verdict: raw dchi2 is **wrong** as evidence. Only two seeds per truth, one pair.
- Test: re-solve this pair on noise-free model histograms (4 solves, about 1 h). If the bias vanishes, veldist causes it.

**2. The good fits sit on a parametrisation edge.**
- Best dchi2 falls as u-p shrinks: 92 (1e-3 to 3e-3), 30 (1e-4 to 3e-4), 14 (1.2e-5 to 3e-5), 0 (about 1e-5). The candidate pool stops at 1e-5 (`grid_v3_driver.py`, `du = 10**uniform(-5,-2)`), where DYNAMITE snaps u to p. So phi = 1.1, psi = 90.1 deg is that floor.
- DYNAMITE allows only psi >= 90 (`physical_system.py:781`). An optimum at psi < 90 would also pile up here. The trend below phi = 6 deg cannot tell.
- The other psi = 90 edge (u near 1, phi near 90) got no ridge sampling. Only 3 of 74 models with phi > 45 have dchi2 < 1000. The GP there says 105 +/- 357.
- p is not at a bound (best 0.975).
- Verdict: **unsupported** geometry; effect on M_BH unknown.
- Test: 4 models on the mirrored sky plus 4 near u = 1, about 53 core-h.

**3. "1 deg moves chi2 by 115-152" is misread (doc 04).**
- The numbers reproduce (152.5, 115.7), but phi also changes by 14.6 and 15.5 deg.
- The trend is smooth, about 9 per degree of phi. It is geometry, not library noise. Near-replicas scatter by 0.2-1.2.
- Verdict: **wrong** as "roughness".

**4. "The penalty was a modelling artefact" is overstated (TASKS).**
- Swapping inner dark mass for a 15k point costs +70.9 triaxial, -3.1 axisymmetric. This **holds**.
- But 30k costs +190 triaxial and **+235 axisymmetric**. Too much central mass is rejected in both.
- With inner dark mass removed and all else fixed, chi2 is a clean parabola with its minimum at M_BH = 15.9k; 45k is +511 above 15k.
- The axisymmetric models are about 270 worse overall and were not re-optimised. The T400 control has no output.
- Effect: the bulk disfavours 4.5e4 unless finding 1 or the tracer/magnitude work removes it.
- Test: score the 30k and 45k models against mock-calibrated thresholds.

**5. Class minima are uneven, but the sign survives.**
- 175 models at <= 1e3 against 73 at >= 2e4; within dchi2 < 200, 99 against 22. Thinning the low class to 22 moves its minimum by only 4.
- At 2e4, raw is +98; my GP refit gives +78 +/- 15.
- At 4.5e4, the GP gives 120 +/- 125: unconstrained with nuisances free.

**6. sigma_mc = 2.08 and kappa = 0.69 are not error bars.**
- 2.08 comes from 3 seeds of a model at dchi2 = 765. Leave-one-out GP error in the basin is 11-13 rms, with z scatter 1.6-1.7.
- kappa is a regression slope between two statistics, from 0.56 (Gaia) to 1.8 (RVS).
- The median GP draw keeps 6.5 effective samples of 1024. The posterior 158/238/446 is **unsupported**.

## Would Grid v5 answer the question?

**No.** It reuses the v3 pool (same edge, same blind side), kappa and sigma_mc. Wave 1 is 120 Sobol models; in v3 only 1 of 120 came below dchi2 = 990, about 790 core-h per family. It predates the F814W < 18.5 pack.

Order: finding 1 test, finding 2 test, freeze pack and tracer, then a small grid.

## Simplify

| ingredient | verdict | evidence |
|---|---|---|
| veldist + DYNAMITE chi2 | KEEP | carries the central-mass result |
| GP + pocoMC + evidence | REPLACE with a quadratic fit | leave-one-out median error 6.5 vs 6.8, rms 12 vs 13; neither works at 4.5e4 |
| kappa, sigma_mc, tempering | REPLACE with mock calibration | findings 1, 6 |
| u as free parameter | CUT (u = p) if finding 2 passes | always at the edge |
| free p | KEEP for now | 0.990 costs 60, 0.996 about 113, not re-optimised |
| families CMC / Plummer / pfseq | KEEP two (CMC, Plummer); CUT pfseq, pfseq46 | pfseq structure is unidentified along a flat valley (doc 19) |
| regulariser scan | ONE-LINE CHECK | +70.9 at lambda = off and 0.5 |
| orbit types, 1 deg twins, other matrix rows | CUT | misread, untested or no effect |

Suggested grid: 2 families x about 60 models in the known basin, about 800 core-h instead of 5,500 (60 is my untested estimate).

## Holds

- Model counts and dchi2 values reproduce; the regulariser does not drive the +71.
- Energy grid: 12 of 30 shells inside 13" (from config).
- PSF is zero in the MUSE/RVS packs and absent for PMs, reasonable for individual stars. The real central limit is two HST apertures inside 10" (doc 05).
- p and u columns being equal is real, not a labelling bug (doc 03).

## Not checked

Orbit pericentres; library convergence with nE or orbit count; doc 08 forecast code; fast-star term; pfseq code; finding 1 for F814W < 18.5.
