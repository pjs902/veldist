# 12 — Per-shell systematic temperature for the bulk chi2 (2026-12-21)

Approved form: -2 ln L = sum_s chi2_s / tau_s, tau_s = 1 + s_sys,s^2 / sigma_stat,s^2 (errors inflated in quadrature
per dataset x radial shell), s_sys measured, not tuned. Nothing in Grid v3, the packs or model dirs was changed; no
launches. Code: `experiments/fitstat/imbh_diag/temperature/tempered_chi2.py` (+ `test_tempered_chi2.py`, 3 tests
pass, ruff/ty clean); node-side reader `extract_shells.py` (copy at `$W/dr4std/imbh_diag/temperature/`) produced
`shells_extract.json`. Outputs: `tau_table.json` (tau, variants, components, V_stat, provenance) and
`tempered_results.json`.

## Definition (why a variance ratio)

A model comparison uses Delta_ij,s = chi2_i,s - chi2_j,s. Inflating errors by tau divides Delta by tau, and the
total variance of Delta (stat + sys) is tau times its statistical variance. So tau_s - 1 = V_sys,s / V_stat,s, with
both variances of the *pairwise model difference*, measured on the same 19 Test-3/Test-4 models (10 IMBH 2-3.9e4,
9-10 no-IMBH; orblib_027_008 is missing from the mocks). Using the absolute chi2_s as the statistical scale fails:
the 528-cell PM histograms carry floored sigmas, and V_stat is not proportional to chi2_s (HST 100-300": chi2 6921,
V_stat 28; 10-30": chi2 86, V_stat 25), because model pairs differ in few modes.

- **V_stat** (MEASURED, HST and MUSE): sample variance over models of chi2_i,s(mock s0) - chi2_i,s(mock s1), Test 4
  IMBH-truth mocks (truth orblib_025_011, two noise draws). Gaia PM and RVS are copied from the real pack in the
  mocks, so their V_stat is INFERRED: HST >300" and MUSE >300" scaled by star count.
- **f_data** (a, MEASURED): quality-only vs production HST pack (Test 3, same models re-solved);
  [s^2(chi2_Q - chi2_P) - V_stat (1 - N_P/N_Q)/2] / V_stat. bright18 / bright18_quality packs were never assembled
  (only checkpoints), so population mix / equipartition is NOT measured.
- **f_mc** (b): sigma_mc = 2.08 per model (doc 04), 2 sigma_mc^2 shared pro rata V_stat (0.06 everywhere).
- **f_twin** (b): the two near-twins in `audit_summary.json` (d psi 1.39, 0.98 deg); mean D_s^2 / V_stat, i.e.
  geometry jitter treated as independent between models (upper end; see variant no_twin).
- **f_geom** (b): Test 2 (triaxial) vs Test X (axisymmetric) shift of Delta(point - extended), pairs
  (fin0_mbh15000, fin1_mbh100) and (fin1_mbh15000, fin1_mbh100); mean G_s^2 / (2 V_stat).
- **f_mock** (c): Test 4 Delta(truth - orblib_026_006); only its positive part is bias (the truth should win),
  [max(0, mean)^2 - V_pair/2] / V_stat, a lower bound.

Combined in quadrature (variances add): tau = 1 + f_data + f_mc + f_twin + f_geom + f_mock ("full").

## tau table

| dataset | shell (") | V_stat | f_data | f_mc | f_twin | f_geom | f_mock | tau full | no_twin | no_geometry |
|---|---|---|---|---|---|---|---|---|---|---|
| hst_pm | <10 | 0.13 | 0.01 | 0.06 | 1.90 | 4.92 | 0.00 | 7.9 | 6.0 | 1.1 |
| hst_pm | 10-30 | 25.41 | 0.00 | 0.06 | 0.04 | 0.21 | 0.00 | 1.3 | 1.3 | 1.1 |
| hst_pm | 30-100 | 36.78 | 0.10 | 0.06 | 15.97 | 6.53 | 15.82 | 39.5 | 23.5 | 17.0 |
| hst_pm | 100-300 | 28.03 | 7.88 | 0.06 | 278.34 | 25.54 | 10.10 | 322.9 | 44.6 | 19.0 |
| hst_pm | >300 | 13.52 | 0.02 | 0.06 | 11.47 | 0.51 | 0.00 | 13.1 | 1.6 | 1.1 |
| veldist | 10-30 | 0.56 | 0.00 | 0.06 | 0.05 | 0.39 | 0.00 | 1.5 | 1.5 | 1.1 |
| veldist | 30-100 | 13.54 | 0.00 | 0.06 | 0.91 | 0.02 | 0.02 | 2.0 | 1.1 | 1.1 |
| veldist | 100-300 | 2.53 | 0.69 | 0.06 | 100.69 | 4.31 | 0.00 | 106.7 | 6.1 | 1.8 |
| veldist | >300 | 0.50 | 0.03 | 0.06 | 75.97 | 0.48 | 0.02 | 77.6 | 1.6 | 1.1 |
| gaia_pm | >300 | 18.45 | 0.38 | 0.06 | 60.45 | 0.70 | 0.00 | 62.6 | 2.1 | 1.4 |
| rvs | >300 | 0.99 | 0.04 | 0.06 | 3.64 | 0.01 | 0.00 | 4.8 | 1.1 | 1.1 |

The data-selection systematic is confined to HST 100-300" (f 7.9); geometry (twins, triaxial vs axisymmetric)
dominates 30-300" and the outer MUSE/Gaia shells; HST 10-30" is almost purely statistical (tau 1.3).

## Tempered deltas (kinematic chi2 only; mass-constraint term not tempered and not included)

| comparison | raw | full | no_twin | no_geometry | no_mock |
|---|---|---|---|---|---|
| Test 1: 38.6k (025_011) - 165 (026_006), production | 147.6 | 18.6 | 36.3 | 43.6 | 19.5 |
| Test 3: best IMBH 20.7k (027_004) - 165 | 98.2 | 20.2 | 20.2 | 19.8 | 20.8 |
| Test 3 quality pack: 38.6k - 165 | 157.2 | 18.6 | 34.7 | 41.2 | 19.5 |
| Test 2: point 15k - extended (triaxial) | 70.9 | 3.1 | 4.9 | 5.0 | 3.5 |
| Test X: point 15k - extended (axisym) | -3.1 | -1.6 | -3.9 | -5.8 | -1.6 |
| Test 4 mock s0: truth 38.6k - 165 | 44.0 | -6.5 | 6.4 | 3.5 | -6.0 |
| Test 4 mock s1: truth 38.6k - 165 | 62.6 | -0.4 | 12.5 | 12.9 | -0.0 |
| Test L lambda off / 0.05 / 0.5 / 5 (point - ext) | 70.9 / 70.9 / 70.9 / 70.6 raw, 3.1 / 3.1 / 3.1 / 3.1 full | | | |

Statistical sd of a tempered pairwise Delta (pair-averaged, sqrt(sum V_stat/tau)): raw 11.9, full 5.4, no_twin 7.3,
no_geometry 8.3. Test L: the regulariser does not move the point-vs-extended Delta (70.6-70.9 raw for lambda 0-5).

**Closure test.** With tau built without the mocks (no_mock), the IMBH-truth mocks give Delta(truth - null) = -6.0
and -0.0: the truth is no longer rejected (raw: +44.0, +62.6). Only two noise draws; null-truth mocks have not run.

**Where the residual sits.** Under full tau the Test 1 Delta of +18.6 is +14.0 from HST 10-30" (raw 18.3, tau 1.3),
+2.0 MUSE 10-30", +1.2 HST 30-100", and <0.6 everywhere else. Best IMBH (Test 3): +15.6 of +20.2 from HST 10-30".
In the mocks the same shell gives -9.0 / +0.2 for the truth, so the real-data 10-30" penalty is about 3.5 sd (V_pair
42) for the coupled CMC-template IMBH models, consistent with doc 05 (IMBH model 0.6-0.7 km/s too hot at 11-14").
The decoupled point mass (Test 2) is +3.1 tempered (+2.3 from 10-30").

## M_BH profile (tempered, 38 models with per-shell chi2: 20 Test 3 + 18 more from grid_v3_decomp.json)

| M_BH bin | n | raw Delta (best) | full Delta (best) | no_twin | no_geometry |
|---|---|---|---|---|---|
| 0-1000 | 16 | 0.0 (026_006_ml02.45) | 0.0 (016_001_ml02.49) | 0.0 | 0.0 |
| 1000-10000 | 3 | 35.0 (017_001_ml02.46) | 2.1 (017_006_ml02.48) | 7.6 | 18.3 |
| 10000-20000 | 3 | 139.0 (017_003_ml02.46) | 10.8 (017_007_ml02.50) | 11.0 | 21.8 |
| 20000-30000 | 11 | 98.2 (027_004_ml02.49) | 10.5 (022_002_ml02.45) | 18.7 | 32.5 |
| 30000-50000 | 3 | 147.6 (025_011_ml02.52) | 13.8 (017_010_ml02.59) | 33.7 | 52.1 |
| 50000-1000000 | 2 | 363.1 (017_011_ml02.64) | 47.7 (017_011_ml02.64) | 139.4 | 202.0 |

The profile is over a hand-picked 38-model subset (ladder orblib_017_* at fixed geometry + Test 3 picks), not the
grid. A Grid v3 profile needs per-shell chi2 for all 372 models: run `audit_diag/decompose_grid_v3_chi2.py`
(deliv1 mode) over all_models.ecsv (~75 s per model, doc 05/Test 3 timing), then `_profile` on that pool.

## Not checked / limits

- V_stat rests on two mock draws (one realisation of the noise difference); no uncertainty on tau is given.
- Population-mix / equipartition systematic not measured (bright18 packs not built); it would most likely enter at
  HST 10-30", the one shell that still carries a penalty.
- Gaia/RVS V_stat inferred by star-count scaling; f_twin assumes geometry jitter is independent between models.
- The twins and Test 2/X are single pairs; the profile minimum switches to orblib_016_001 under tempering.
