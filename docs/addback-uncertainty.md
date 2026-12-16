# Addback rotation-curve uncertainty (quantification only)

Script: `experiments/fitstat/work/addback_unc.py`; figure: `experiments/fitstat/work/addback_unc.png` (a: sigma(v_add) vs R with stat errors; b: correlation of v_add(R) with v_add(R_ref)).
Nothing in the pipeline or notebooks was changed.

## 1. Fit and pcov

- Source: `HST_rotation/interpolate_1d_rotation_curve.ipynb` cells 3, 13-14. 12 oMEGACat II ring means (`rotation_profile.fits`, R = 21-341") plus 20 Bianchini+2018 points (R = 4.3-14.8 arcmin, 258-886"), 5-parameter odd/even polynomial through the origin, `curve_fit(f, X, Y, sigma=Yerr)`.
- The first `curve_fit` (rings only) is overwritten by the second; the notebook never keeps `pcov`.
- `absolute_sigma` was NOT set, so scipy rescales pcov by chi2/dof. Refit here: chi2 = 31.5 for 27 dof, scale = 1.168 (S0 pcov is 1.17x the absolute one; sigma 8% larger). Parameters reproduce: e = 2.997e-3, d = -1.188e-5, c = 2.143e-8, b = -1.923e-11, a = 6.85e-15.
- Errors: ring errors are std/sqrt(N) only (back-solved per-star scatter 13.3-17.2 km/s, no systematic). Bianchini: only column 2 of the file is used; I assumed it is statistical (not checked against the paper). **Neither includes Gaia PM systematics.**
- Systematics added here (assumption): Vasiliev & Baumgardt 2021 give spatially correlated PM systematics of ~0.01-0.03 mas/yr. Modelled by exact GLS on the linear model, J^T C^-1 J: S2 = 0.026 mas/yr independent per point; S3 = 0.026 common offset per dataset (rings, Bianchini); S4 = same at 0.010. S3 is a conservative bound: a uniform PM offset largely cancels in an azimuthal tangential mean; only a frame spin or gradient survives.

## 2. sigma(v_add)

K = 4.740470 x 5.494 = 26.044 km/s per mas/yr. Median sigma(v_add) [km/s] over the 1404 HST apertures (`hst_veldist_pm_2dhist.npz`, R = 0-377") per radial range:

| scenario | R<30 | 30-100 | 100-200 | 200-300 | 300-380 |
|---|---|---|---|---|---|
| S0 as run | 0.08 | 0.15 | 0.11 | 0.11 | 0.14 |
| S1 absolute_sigma | 0.07 | 0.14 | 0.10 | 0.10 | 0.13 |
| S2 +0.026 indep. | 0.17 | 0.34 | 0.29 | 0.27 | 0.30 |
| S3 +0.026 common | 0.16 | 0.38 | 0.46 | 0.43 | 0.39 |
| S4 +0.010 common | 0.10 | 0.23 | 0.26 | 0.23 | 0.22 |

Reference scale: v_add itself is ~1.4 km/s at 20" and ~7 km/s beyond 150". Peak sigma at R ~ 80", minimum at ~ 200".

Correlation: the covariance is rank 5 and dominated by two modes (S0 eigenvalues of W^1/2 Sigma W^1/2: 26.6, 18.5, 0.7). Correlation of v_add(100") with v_add(R) falls below 0.5 at R ~ 197" (S0, 97" lag) and goes negative beyond (-0.40 at 300"); from 50" the 0.5 lag is 134". Correlation length ~ 100-130" for S0-S2. With a common-mode systematic (S3) the curve shifts coherently: corr stays > 0.8 across the whole field.

## 3. Comparison

(a) Per-aperture statistical error of the mean tangential velocity, sigma_obs/sqrt(N_b), uses the ring-derived scatter at each bin radius: median 0.65-0.75 km/s per aperture at all radii (ring means 0.20-1.1 km/s). The as-run fit error (0.1 km/s) is ~5-7x smaller than the per-aperture error. S3 is 0.4-0.7x the per-aperture error but coherent across all 1404 bins.

(b) Rough per-star likelihood cost of a 1-sigma coherent shift, Delta(-2lnL) = sum_b N_b dv_b^2 / sigma_obs^2. The eigenvalues of W^1/2 Sigma W^1/2 (W = N_b/sigma_obs^2) are the cost of a 1-sigma shift along each mode; the trace is the expected cost.

| scenario | all 1404 apertures (N = 605,648): trace / top modes | R<30" (25 apertures, N = 10,518): trace |
|---|---|---|
| S0 | 46 / 27, 18, 0.7 | 0.28 |
| S1 | 39 / 23, 16, 0.6 | 0.24 |
| S2 | 264 / 173, 89, 1.9 | 1.3 |
| S3 | 582 / 560, 20, 1.5 | 1.2 |
| S4 | 184 / 164, 19, 1.0 | 0.50 |

For comparison: the IMBH discriminator at R<30" is Delta(-2lnL) ~ -199 (1e4 vs 3.2e4 Msun); the addback uncertainty there costs 0.2-1.3, i.e. <= 0.7%. The cost lives at R > 50", where there is no IMBH sensitivity. These are upper bounds for a model with fixed mean: orbit weights absorb part of a coherent mean shift (production DYNAMITE can rotate), and the IMBH changes dispersion, not the mean.

## 4. Recommendation

- **IMBH question: ignore.** Addback uncertainty is <1% of the R<30" signal even under the conservative S3.
- **Hygiene regardless:** save `popt`, `pcov` and the absolute_sigma choice with the curve (one line); report S0-S4 as the systematic envelope in the paper.
- **If the outer-field rotation/anisotropy result is to carry an error budget (total cost 40-580 per 1-sigma mode, i.e. not negligible against the 1257 production unit):** the cheapest option is a sensitivity pair of addback reruns shifted by +/-1 sigma along the leading 1-2 modes (2-4 runs, each a normal addback fit). Marginal Woodbury (Sigma_m has rank <= 5, effectively 2 modes: aperture-global low-rank update, extra cost ~ r x one O(N_bins K^2) pass, small versus the solve) is the correct form but couples apertures, so it does not fit the per-aperture block design; fitting 2-5 nuisance parameters is equivalent and similar cost. Neither is needed for the headline.
- Caveat: S3 and S2 rest on the assumed 0.026 mas/yr; the as-run S0 omits Gaia systematics altogether.
