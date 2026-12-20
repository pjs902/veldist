# Test 1: inner apertures, best IMBH vs best no-IMBH Grid v3 model (2026-12-20)

Read-only. Models from `grid_v3/NGC5139_output/all_models.ecsv` (372 done): best M_BH >= 3e4 is row 311 `orblib_025_011` (M_BH 3.86e4, mscale 4.06, rscale 1.37, ML 2.52, kinchi2 10977.68); best M_BH <= 1e3 is row 318 `orblib_026_006` (M_BH 165, mscale 6.52, rscale 1.45, ML 2.45, kinchi2 10830.12). Delta kinchi2 = +147.6. Both re-scored with a patched copy of `audit_diag/decompose_grid_v3_chi2.py` (reconstructed kinchi2 and chi2 match the table to < 0.05). Code: `experiments/fitstat/imbh_diag/test1/decomp_test1.py`, output `out_test1.json` (per-aperture arrays). Node job `imbh_diag_test1` (2 workers, 209 s).

## Delta chi2_kin (IMBH minus no-IMBH) by dataset and radial shell (arcsec)

| dataset | <10 | 10-30 | 30-100 | 100-300 | >300 | total |
|---|---|---|---|---|---|---|
| HST PM (1406 ap) | +0.4 | +18.3 | +46.9 | +60.8 | +7.3 | +133.7 |
| Gaia PM | | | | | +28.0 | +28.0 |
| MUSE LOS | | +3.0 | +0.5 | -19.7 | +1.4 | -14.8 |
| RVS | | | | | +0.7 | +0.7 |

Total +147.6. Exact per-star -2 ln L difference (same split): HST +3.7, +40.9, +48.9, +50.1, +17.6 (=+161.1); Gaia +51.2; MUSE +2.6, -0.7, -12.5, +1.0 (=-9.6); sum +202.9. Mass-constraint chi2 adds +71.6 (298.6 -> 367.9 intrinsic, +2.2 projected), spread over all radii (polar 15-30: +13.1, 30-100: +23.7, 100-300: +8.8, >300: +23.7), so table chi2 differs by +219.

Absolute chi2_kin, no-IMBH / IMBH: HST 8756.3 / 8890.0; Gaia 1190.9 / 1218.9; MUSE 795.5 / 780.7; RVS 87.4 / 88.1. Only two HST apertures lie inside 10 arcsec.

## 7 innermost HST apertures (r = 3.5-13.7 arcsec)

sigma and excess kurtosis are from the K=23 PM histograms (pooled x/y marginals; data and models treated identically, so compare differences, not absolute values). lo = no-IMBH, hi = IMBH.

| r (") | N | sigma data | sigma lo | sigma hi | kurt data | kurt lo | kurt hi | chi2 lo | chi2 hi |
|---|---|---|---|---|---|---|---|---|---|
| 3.54 | 519 | 21.40 | 20.56 | 22.05 | -0.38 | -0.42 | -0.17 | 5.8 | 4.9 |
| 5.59 | 455 | 20.88 | 20.49 | 21.73 | -0.26 | -0.42 | -0.26 | 4.1 | 5.5 |
| 11.18 | 426 | 20.48 | 20.25 | 21.08 | -0.43 | -0.42 | -0.38 | 3.0 | 4.3 |
| 11.52 | 376 | 20.40 | 20.22 | 21.03 | -0.31 | -0.42 | -0.38 | 3.3 | 5.0 |
| 12.50 | 331 | 20.77 | 20.24 | 20.97 | -0.61 | -0.42 | -0.38 | 9.8 | 9.2 |
| 13.51 | 487 | 20.37 | 20.14 | 20.82 | -0.44 | -0.42 | -0.40 | 2.3 | 3.3 |
| 13.73 | 420 | 20.25 | 20.13 | 20.81 | -0.47 | -0.43 | -0.39 | 3.7 | 5.0 |
| sum | | | | | | | | 32.1 | 37.1 (+5.0) |

The no-IMBH model is 0.2-0.8 km/s too cold in the centre and the IMBH model 0.6-0.7 km/s too hot; the data sit between them. Per-aperture chi2 is about 3-10 (528 cells), so the centre is fit by both. MUSE innermost 7 apertures (15-40"): data sigma 17.8-20.5 km/s, models 19.4-20.1 (lo) and 19.5-20.7 (hi); chi2 sums 17.8 (lo) vs 21.5 (hi). HST shell-averaged sigma_PM at <60"/60-120"/120-240"/240-400": lo 19.40/17.98/16.03/14.38, hi 19.59/17.95/16.03/14.41, so the IMBH changes the dispersion profile only inside about 60".

## sBH and central dark mass enclosed (3D, spherical Gaussians from `mge_sbh_cmc5e3.ecsv` x mscale, rscale; D = 5494 pc; template total 4.68e4 x mscale)

| radius (") | sBH lo | sBH hi | + point mass lo | + point mass hi |
|---|---|---|---|---|
| 10 | 1.39e4 | 0.93e4 | 1.41e4 | 4.79e4 |
| 30 | 4.02e4 | 2.64e4 | 4.04e4 | 6.50e4 |
| 100 | 1.24e5 | 0.80e5 | 1.24e5 | 1.19e5 |
| 300 | 2.09e5 | 1.33e5 | 2.09e5 | 1.72e5 |
| total | 3.05e5 | 1.90e5 | | |

## Reading

- The grid's penalty is not in the centre. Inside 10" the HST delta chi2 is +0.4 (two apertures), inside 14" the seven innermost apertures are +5.0. 81% of the +133.7 HST penalty is at 30-300" (+107.7), and the further Gaia (+28.0) and mass-constraint terms (+71.6) are also outer. MUSE prefers the IMBH model by 14.8, all of it at 100-300".
- At 10" the IMBH model has 3.4x the enclosed dark mass of the no-IMBH model (4.8e4 vs 1.4e4); at 100" they are equal (1.19e5 vs 1.24e5), and at 300" the IMBH model has 3.7e4 (18%) less dark mass, because the coupled sBH template shrinks as mscale falls from 6.5 to 4.1. That outer deficit sits where the chi2 penalty is.
- Not checked: sigma and kurtosis are computed from binned histograms of both data and model, not from the stars; the model mass profile ignores the 0.9999 axis ratio; stellar mass (ML 2.45 vs 2.52, +3%) not included in the table. Radial-shell mass consistency was not re-derived from the orbit weights.
