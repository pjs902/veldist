# 16. Is the HST astrometric-quality selection velocity-dependent in the centre?

Read-only study, local compute, nothing launched. Scripts and full tables: `experiments/fitstat/imbh_diag/selection/`
(`common.py`, `selection_vs_velocity.py` -> `selection_tables.txt`, `selection_results.json`; `bright_and_efficiency.py` -> `bright_tables.txt`, `bright_results.json`).
Exploration scripts `explore*.py` in the same folder are scratch (column and flag provenance checks).

## Data and definitions

- Parent: every star in `astrometry.fits` (oMEGACat HST, 1,482,835 rows) with a measured PM inside R < 30" of the AvdM10 centre (RA0, DEC0 as in the production builder): 30,506 stars (300 inside 3", 3,596 inside 10").
- Speed: |v| = hypot(pmra_corrected, pmdec_corrected) x 4.74047 x 5.494 km/s per mas/yr. This is the *measured* speed (noise included).
- Magnitude: F814W `corrected_mag` from `F814W_photometry.fits` (row-aligned with astrometry.fits; verified on all real IDs). The `merged.parquet` F814W column is NaN for 82% of rows (it is only filled for stars passing a photometric selection), so it cannot be used to measure a pass fraction; with the photometry file 90% of stars have a magnitude.
- HQ = `selection_hq_astrometry` in merged.parquet. It is *not* exactly decomposable from the catalogue columns: `hst_pm_hq_flag` & both phot_hq flags reproduces 94.8% of rows, and the remainder is a PM-error/magnitude cut (nothing in the catalogue reproduces it as a clean per-magnitude percentile; q=1 stars reach F814W 24.2 and PM-error rank 1.0 within 0.5-mag bins). I therefore report HQ as a whole plus the sub-criteria I can compute.
- Sub-criteria computed: `hst_pm_hq_flag`, phot_hq (F814W, F625W), QFIT > 0.95, neighbour flux o < 0.2, saturation (brightlist_flag = 0), F814W < 23, PM-error percentile < 0.9 within 0.5-mag bins (whole catalogue), and the Haeberle+24 cuts exactly as `core_tail/build_core_tail.py::qa_mask` split into nused >= 20, baseline >= 20, (nfound-nused)/nfound < 0.15, PM error < 0.194 mas/yr, chi2 < 10 on both axes. The thresholds QFIT 0.95, o 0.2 and PM-percentile 0.9 are mine, not oMEGACat's.
- Crowding: catalogue neighbours within 2.5" (terciles) as a stratum; the o flux ratio is used as the blending diagnostic.
- Errors: Wilson 1-sigma intervals. Independence test: logistic regression of pass on (F814W bin x R bin x crowding tercile) with and without |v| bins (likelihood-ratio test), plus a log-odds slope per 10 km/s.

## Result 1: pass rate vs |v| (R < 30", all magnitudes pooled)

| cut | 0-20 | 20-40 | 40-60 | 60-80 | >80 |
|---|---|---|---|---|---|
| HQ | 0.436 | 0.422 | 0.354 | 0.047 | 0.006 |
| Haeberle qa | 0.741 | 0.722 | 0.635 | 0.170 | 0.015 |
| HQ or qa (core_tail union) | 0.750 | 0.732 | 0.643 | 0.172 | 0.015 |
| QFIT > 0.95 | 0.800 | 0.781 | 0.686 | 0.222 | 0.096 |
| PM-error pct < 0.9 | 0.961 | 0.953 | 0.903 | 0.543 | 0.357 |
| baseline >= 20 | 0.784 | 0.760 | 0.682 | 0.256 | 0.045 |
| not saturated | 0.996 | 0.996 | 0.993 | 0.959 | 0.892 |

Statistical errors are 0.002-0.007 for |v| < 60, 0.01-0.02 for 60-80, 0.002-0.014 for > 80 (all rows in `selection_tables.txt`). Inside 3" the pass rates are consistent with the outer ones within about 1-2 sigma for |v| < 60 (HQ 0.52, 0.47, 0.48; n = 91, 131, 54) and the 60+ bins hold only 12 stars each.

## Result 2: is it "fast and faint/blended" or "fast and failing"?

- Magnitude confound is large: pass rates fall from ~0.85 (F814W 17-19) to ~0.1 (F814W > 22) for HQ, and the fast-star sample is dominated by faint stars. Direct standardisation (fixed F814W bin x R bin, finite magnitude only): HQ pass fraction of |v| >= 60 stars is lower than that of |v| < 20 stars by 0.264 +- 0.006, qa by 0.610 +- 0.008, QFIT by 0.582 +- 0.010. So the fast-star deficit survives magnitude control.
- At fixed magnitude the fast stars are far more blended: median neighbour flux o at F814W 18-19 is 0.04 for |v| < 20 but 0.25 (60-80, n = 11) and 0.27 (>80, n = 26); at 19-20, 0.11 versus 0.32 and 0.63. Median chi2 is 2.1 for slow stars but 9-15 for |v| > 60 at the same magnitude. PM error at fixed magnitude is also 3-10 times larger for |v| > 60. Many of the stars measured at |v| > 60 km/s are therefore bad measurements, not fast stars. This is the identifiability limit: with measured |v| as the covariate, "fails because it is fast" and "is measured fast because it fails" are the same event, and the catalogue alone cannot separate them.
- Median chi2, PM error and o are flat in |v| below 60 km/s at fixed magnitude (rows 17-20 in `selection_tables.txt`, section 5), so no chi2-scales-with-PM-size effect is visible there.

## Result 3: which cut is independent of |v|?

Likelihood-ratio test at fixed (F814W bin x R bin x crowding), sample F814W < 20 (PM error < 2 km/s, so measured v is close to true v):

| cut | |v| < 60: chi2/dof, p | slope per 10 km/s | |v| < 80: p |
|---|---|---|---|
| HQ | 2.7/2, 0.25 | -0.03 +- 0.02 | 3e-10 |
| HQ and qa | 2.5/2, 0.29 | -0.03 +- 0.02 | 1e-9 |
| HQ or qa | 12.6/2, 0.0018 | -0.09 +- 0.03 | 1e-18 |
| Haeberle qa | 10.2/2, 0.006 | -0.08 +- 0.03 | 3e-17 |
| qa and phot flags | 5.4/2, 0.067 | -0.05 +- 0.02 | 3e-12 |
| QFIT, PM-error, chi2, baseline, nused fraction | p = 3e-4 to 6e-5 | -0.1 to -0.5 | < 1e-12 |
| saturation | p = 0.53 | 0.00 +- 0.12 | 0.72 |

Adding o-bin strata does not change the picture (HQ |v| < 60: p = 0.82). Conclusions:

1. HQ (and HQ and qa) is statistically independent of |v| for F814W < 20 and |v| < 60 km/s (log-odds slope -0.03 +- 0.02 per 10 km/s, i.e. about 0.5% in pass fraction per 10 km/s). The union HQ or qa, which core_tail uses, is not: it slopes by -0.09 +- 0.03 per 10 km/s (about 2% per 10 km/s) because qa admits more faint blended stars at low |v|.
2. No cut is independent once |v| > 60 km/s. The drop is steep for every cut except saturation, which is irrelevant.
3. Seven Haeberle+24 stars A-G (all |v| = 65-115 km/s, R < 2.5", 206-228 neighbours within 2.5"): HQ fails A, B, E, G (4 of 7), qa passes all 7, QFIT/o fail A, C, B, E, G. So HQ alone would remove most known fast stars; this is the empirical selection effect.

## Result 4: efficiency eps(|v|, F814W, R)

Use the empirical table (full R<10 and R 10-30 grids, 7 magnitude bins, 5 speed bins, Wilson errors, for HQ, qa, HQ or qa and qa+QFIT+o) in `bright_tables.txt` and `bright_results.json` as eps. Representative values for HQ or qa, R < 10" (pass +- 1 sigma [n]):

| F814W | 0-20 | 20-40 | 40-60 | 60-80 | >80 |
|---|---|---|---|---|---|
| 17-18 | 0.92 +- 0.03 [65] | 0.94 +- 0.02 [89] | 0.91 +- 0.05 [34] | none | none |
| 18-19 | 0.96 +- 0.02 [145] | 0.95 +- 0.02 [184] | 0.90 +- 0.03 [77] | 1.00 +- 0.12 [3] | 0.00 +- 0.08 [5] |
| 19-20 | 0.90 +- 0.02 [193] | 0.92 +- 0.02 [301] | 0.85 +- 0.04 [81] | 0.50 +- 0.19 [6] | 0.00 +- 0.10 [4] |
| 21-22 | 0.65 +- 0.03 [234] | 0.73 +- 0.02 [394] | 0.66 +- 0.04 [137] | 0.30 +- 0.09 [23] | 0.06 +- 0.04 [34] |

Pooled over R < 30" the 60-80 bin is 0.15-0.45 for F814W 18-21 and the > 80 bin is 0.00-0.14 for F814W < 20 (n = 8-55 per cell). The 60+ cells are too sparse for a smooth eps(|v|, mag, R) in the inner 10" (typically 3-30 stars per cell), so the uncertainty on eps there is 10-25% absolute, and the 60-80 and > 80 bins mix real fast stars with bad measurements.

Recommendation: for a selection-corrected per-star likelihood use HQ and qa (or HQ) restricted to F814W < 20 and treat eps as constant for |v| < 60 (the value is the per-magnitude pass fraction above, and eps = 1 if the same cut is applied to the model sample by construction). Do not assume eps constant above 60 km/s, and do not use a cut whose >60 km/s eps is derived from measured speeds without stating that it is partly a blending effect.

## Counts (measured PM, parent = all measured-PM stars)

| cut | N R<3 | v>60 / 70 / 80 | N R<10 | v>60 / 70 / 80 |
|---|---|---|---|---|
| parent | 300 | 24 / 16 / 12 | 3,596 | 208 / 158 / 143 |
| HQ | 139 | 4 / 2 / 1 | 1,456 | 7 / 2 / 1 |
| HQ and qa | 138 | 4 / 2 / 1 | 1,430 | 7 / 2 / 1 |
| HQ or qa | 229 | 8 / 4 / 2 | 2,517 | 26 / 9 / 4 |
| Haeberle qa | 228 | 8 / 4 / 2 | 2,491 | 26 / 9 / 4 |
| qa, phot flags | 147 | 5 / 3 / 1 | 1,564 | 11 / 4 / 1 |
| QFIT > 0.95 | 228 | 6 / 2 / 0 | 2,679 | 31 / 14 / 10 |
| PM-error pct < 0.9 | 284 | 16 / 9 / 7 | 3,335 | 91 / 60 / 51 |
| chi2 < 10 | 284 | 21 / 14 / 11 | 3,292 | 144 / 108 / 96 |

All other cuts are in `selection_tables.txt`. Under HQ or qa, 26 stars with |v| > 60 sit inside 10" although only 7 are Haeberle stars (R < 2.5"); I did not check whether the other 19 are real.

## Not checked

- HQ's exact definition (the extra PM-error/magnitude cut is not reconstructed); thresholds QFIT 0.95, o 0.2 and PM percentile 0.9 are my choices.
- True speed vs measured speed: no deconvolution of PM noise, so eps is a function of measured |v|. Bad-measurement speeds above 60 km/s cannot be separated from real ones with this catalogue.
- Gaia-based or DR4 selections; the 7,739 astrometry rows without a real ID (their flags are missing and they count as fails); the Haeberle-star pass flags beyond the table above.
- Local density strata use catalogue neighbours at 2.5"; a mock-injection completeness test would be the clean way to measure eps and was not run.
