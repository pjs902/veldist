# 20. Energy equipartition in the HST PM sample and the magnitude cut (2026-12-21)

Code: `experiments/fitstat/imbh_diag/equipartition/` (= `$W/dr4std/imbh_diag/equipartition/`):
`measure_equipartition.py` (run by `run_equipartition.sh`, node job `equip20_n12`), `plot_equipartition.py`,
`node_out/equip_results.json` (all numbers below), `node_out/equip_apertures.npz` (per production aperture).
Figures: `20-figs/`. Verification packs: `t3_pack_nomember/run_t3_cut.sh` (variants `cut18.5`, `cut19.0`).

## Question

Test 3 re-solves of 20 frozen Grid v3 models gave best-IMBH minus best-no-IMBH kinchi2 = +98.2 with the production
HST pack (all magnitudes) and -31.9 with the F814W < 18 pack (bright18). The production penalty sits at HST 30-300"
and corresponds to ~0.06% shifts in sigma. Hypothesis: fainter (lower-mass) main-sequence stars are kinematically hotter
(partial equipartition, sigma ~ m^-eta), and the magnitude mix of the HST sample changes with radius, so the
all-magnitude sample has a spurious sigma(R) shape that a single-tracer model must absorb.

## Method

- **Stars.** Production HST selection (HQ astrometry & membership, 610,846 stars), loaded with
  `build_t3_pack.load_hst_stars` (bit-identical to the production builder). F606W/F814W from the oMEGACat
  photometry files (`hybrid/phot_qual.npz`, row alignment asserted): every production star has F814W there.
  The merged.parquet F814W used by bright18 is finite for only 40.2% of production stars: 58,923 stars have F814W < 18
  in the photometry file against 54,826 in merged.parquet (where both exist they agree exactly). bright18 therefore
  also dropped ~4,100 bright stars and put 42 apertures (not 10) on the all-star fallback.
- **Fit.** PMs rotated to (v_R, v_T) with the full 2x2 error covariance. Per radial annulus and F814W bin, ML fit of
  the two means, two dispersion scales and an outlier fraction (<= 0.2, 50 km/s Gaussian). The dispersion of star i is
  a x sigma_profile(R_i), the profile coming from all stars in 27 fine log annuli, so stars at different radii inside
  one annulus do not bias the comparison. Ratio = a(bin) / a(reference), reference = F814W < 17.5 (turnoff, SGB,
  giants) in the same annulus. Errors from the numerical Hessian. A mock self-test (known ratio 1.10, correlated
  heteroscedastic errors, 2% outliers) recovers the ratio within its error.
- **Mass.** MIST v1.2, [Fe/H] = -1.75, 12.6 Gyr, ACS/WFC (`mist_feh-1.75_age10.10_acswfc.txt`), shifted so the
  isochrone turnoff (bluest MS point) lands on the observed ridge turnoff (F814W = 17.55). The required shift is
  14.14 mag (nominal (m-M)_0 + A_F814W = 13.92) and the colour shift 0.20 (nominal 0.12); the MS ridge then agrees
  with the isochrone colour within 0.005 mag at F814W 17.5-20.5 and within 0.05 mag at 21-22.5. Masses: 0.77 (17.5),
  0.75 (18), 0.68 (19), 0.58 (20), 0.48 (21), 0.37 (22), 0.23 (23) Msun. The reference group spans 0.77-0.79 Msun.
  The mass scale is approximate (one isochrone for a multi-population cluster); eta inherits that.

## 1. The effect is measured

Figure `20-figs/fig20_1_sigma_ratio_vs_mass`: sigma(m)/sigma_ref rises steadily towards low mass in every annulus
outside ~30". Example, 150-200" (radial / tangential, errors 1.1-1.3%):

| F814W | 17.5-18 | 18-18.5 | 18.5-19 | 19-19.5 | 20-20.5 | 21-21.5 | 22-22.5 | 22.5-23 |
|---|---|---|---|---|---|---|---|---|
| mass (approx.) | 0.76 | 0.73 | 0.69 | 0.65 | 0.56 | 0.45 | 0.34 | 0.27 |
| ratio R | 1.012 | 1.010 | 1.010 | 1.032 | 1.027 | 1.047 | 1.046 | 1.056 |
| ratio T | 0.998 | 1.016 | 1.007 | 1.028 | 1.041 | 1.061 | 1.082 | 1.093 |

eta per annulus (both components fitted together; figure `fig20_2_eta_vs_R`):

| R (") | 10-20 | 20-30 | 30-50 | 50-75 | 75-100 | 100-150 | 150-200 | 200-300 | 300-450 |
|---|---|---|---|---|---|---|---|---|---|
| eta | 0.038 +- 0.053 | 0.076 +- 0.029 | 0.110 +- 0.014 | 0.127 +- 0.010 | 0.075 +- 0.009 | 0.094 +- 0.006 | 0.079 +- 0.005 | 0.064 +- 0.004 | 0.088 +- 0.017 |
| eta_R | 0.050 | -0.008 | 0.089 | 0.082 | 0.074 | 0.084 | 0.065 | 0.050 | 0.064 |
| eta_T | 0.026 | 0.160 | 0.132 | 0.171 | 0.076 | 0.103 | 0.094 | 0.078 | 0.111 |

- Linear fit: eta(R) = 0.091 - 0.059 log10(R/100") (chi2 = 23.0 for 7 dof: the scatter between annuli exceeds the
  errors, and per-annulus power-law chi2 reaches 48/21 at 50-75", so sigma ~ m^-eta is an approximation).
- Tangential eta exceeds radial eta in 8 of 9 annuli. Faint stars also rotate faster by 0.2-0.6 km/s at 50-200"
  (e.g. +0.18 +- 0.08 km/s at 150-200", +0.56 +- 0.18 at 50-75").
- **Not an error-model artefact:** all errors x1.3 gives eta(R) = 0.087 - 0.070 log10(R/100"); within each bin the
  low-error and high-error halves agree (mean ln ratio difference 0.0018 +- 0.0019); the quality-only selection (no
  CMD/membership cut) gives 0.090 - 0.032 log10(R/100").
- Literature: Haeberle et al. 2025 (oMEGACat VI, ApJ 983, 95; abstract checked) report partial equipartition in the
  centre that decreases outward, with the radial component's spatial dependence stronger than the tangential one.
  Our eta also decreases outward beyond ~60". I did not verify their eta values in the paper body, and did not find
  or verify the Watkins et al. 2022 numbers; no literature eta is quoted here.

## 2. Magnitude mix per aperture and predicted bias

Figure `fig20_3_mix_and_bias`: the faint fraction (F814W > 21) climbs from ~0.13 at 20" to ~0.48 at 400" (crowding
completeness), while 17.5-19 falls from 0.30 to 0.15. With the fitted eta(R), the all-magnitude dispersion exceeds the
reference-population dispersion by 2.1-4.1% per aperture, with a radial shape: ~3.5% inside 20", a minimum ~2.6% at
100", rising again to ~3% at 300" (N-weighted shell means 4.0, 3.2, 2.8, 2.9, 3.0% for <10, 10-30, 30-100, 100-300,
>300").

## 3. Do the tracer density, Gaia and MUSE describe the same population?

- **MGE (`numdens_mge`).** Inside 150" the MGE comes from JWST counts with "mag < 22" (filter unknown,
  completeness-corrected; `omegaCen/numdens/CLAUDE.md`), outside from Gaia DR4 member densities. Number density of each
  HST magnitude group per aperture divided by the MGE, normalised at 100-300" (figure `fig20_5_density_over_mge`):
  F814W < 17.5 is 1.27-1.34x the MGE inside 100"; 17.5-19 is 1.08-1.16x; 19-21 follows it within 0.80-1.0; 21-23 drops
  to 0.27-0.50 (incompleteness and possibly mass segregation). The bright kinematic tracer is more centrally
  concentrated than the MGE tracer by ~30% over 10-100". This mixes selection efficiency (HQ pass rates depend on
  magnitude and crowding) with real segregation; I cannot separate them without completeness. The bright drop at
  300-450" (0.41) is unexplained (footprint edge or selection; not investigated).
- **MUSE LOS.** 24,925 stars (HQ LOS & membership), all with HST F814W (ID match median separation 0.08"): F814W
  quantiles 5/50/95% = 15.0/17.06/17.53; 91% are brighter than 17.5. MUSE is the reference population.
- **Gaia PM (R 300-2400").** 30,186 stars, G 5/50/95% = 14.5/17.9/19.0, i.e. F814W ~14.1/17.4/18.6 using the
  median G -> F814W relation of MUSE stars with both magnitudes. Gaia is the reference population plus a little of
  18-18.6. (That this count equals the HST F814W < 17.5 count, 30,186, is a coincidence; both were checked.)
- Consequence: a mean HST dispersion offset cannot be absorbed by M/L, because MUSE and Gaia (bright) fix the
  normalisation. The cut criterion must use the raw bias, not only its radial shape.

## 4. The cut

Criterion: for each candidate F814W limit, predicted per-aperture bias delta_a = sqrt(<r_i^2>) - 1 from eta(R) and the
stars kept, with the bright18 fallback (apertures with < 10 kept stars use all their stars). Statistical error of a
dispersion is sigma/sqrt(2N) per PM component, so the bias chi2 = sum_a 4 N_a delta_a^2 (approximation: Gaussian
Fisher information, ignores the multinomial floor and veldist deconvolution noise, so it is an upper bound on the
information). Threshold: raw bias chi2 <~ 1, i.e. below the Delta chi2 that moves a model ranking. Figure
`fig20_4_cut_choice`:

| F814W < | stars | fallback apertures | chi2 raw | chi2 mean removed | mean delta |
|---|---|---|---|---|---|
| 17.5 | 30,186 | 93 | 139 | 63 | 1.7% |
| 18.0 | 58,923 | 10 | 14.6 | 13.2 | 0.24% |
| **18.5** | **102,465** | **0** | **1.7** | **0.07** | **0.20%** |
| 19.0 | 160,353 | 0 | 11.4 | 0.41 | 0.41% |
| 19.5 | 228,517 | 0 | 44.6 | 1.5 | 0.69% |
| 20.0 | 297,617 | 0 | 119 | 3.7 | 0.99% |
| 21.0 | 418,588 | 0 | 421 | 9.6 | 1.6% |
| 22.0 | 525,012 | 0 | 1,019 | 10.4 | 2.2% |
| none | 610,846 | 0 | 2,043 | 17.3 | 2.9% |

- **Chosen: F814W < 18.5 (`cut18.5`).** It minimises the predicted bias over all cuts (raw 1.7, shape 0.07), keeps
  102k stars (1.9x bright18's 54.8k, 17% of production) and needs no fallback apertures. Brighter cuts are worse, not
  better: at 18.0 and 17.5 the bias comes almost entirely from the fallback apertures at R > 300", which keep all
  their stars. The 18.5 raw value is slightly above 1; it is a ~0.2% mean offset (stars of 0.72-0.75 Msun), not shape.
- **Second candidate: F814W < 19.0 (`cut19.0`).** Shape chi2 0.41 (below threshold) but raw 11.4 from a 0.4% mean
  offset. Re-solving both tests whether the IMBH Delta chi2 tracks the predicted bias.
- **Mass-dependent rescaling (keep all stars, v -> v / r(m, R)).** Not adopted. The eta(R) uncertainty alone leaves a
  shape chi2 of 0.66 (16-84%: 0.07-3.3), before the larger systematic terms: the power law fits poorly (section 1), the
  mass scale depends on one isochrone, R and T differ, and the mean rotation is also mass-dependent. It is defensible
  only as a sensitivity row, not as the baseline.

## 5. Core and the hybrid central sample

The 5,645-star central sample (qa selection, 7 central apertures, R = 0.3-22", all 7 Haeberle stars kept) spans F814W
17.6/20.2/22.4 (5/50/95%; F606W 18.2/21.2/23.8). Ratio vs the 238 stars with F814W < 17.5: 0.99/0.99 (17.5-19),
0.98/0.93 (19-20), 1.00/0.98 (20-21), 1.02/1.01 (21-22), 1.07/1.04 (> 22), each +-5%. eta_core = 0.031 +- 0.032
(consistent with zero and with the 0.04-0.08 of the inner annuli). With that eta the sample dispersion is +1.2% above
the bright population, chi2-equivalent 4 N delta^2 = 3.1, uncertain by the eta error (0 to ~3x). The Haeberle stars
are not cut (task rule); if the hybrid sample is restricted, the bright part should follow the same F814W < 18.5 rule
and the 7 fast stars be added back explicitly.

## Verification (prepared, launched by the main session)

`t3_pack_nomember/build_t3_pack.py` accepts `cut<X>[_quality]` (prod or quality AND photometry-file F814W < X; same
fallback; parity threshold from `parity_subsample.py`). `run_t3_cut.sh pack` builds cut18.5 and cut19.0 (job
`t3cut_pack_n13`, astro-node-13); `run_t3_cut.sh resolve` re-solves the same 20 frozen models
(`grid_v3_selected_rows.ecsv`); `compare_t3.py` adds the cut* rows to `compare_t3.json` (copied to `t3_pack_nomember/results/compare_t3.json`).
Packs: cut18.5 102,465 stars, cut19.0 160,353, both with 0 fallback apertures; per-star parity r1 = 0.9984 / 0.9989
against finite-N thresholds 0.9948 / 0.9974. Control: the prod re-solve reproduces the original Grid v3 kinchi2
exactly (max |d kin| = 0.000).

## Verification result (20 frozen Grid v3 models, 10 IMBH + 10 no-IMBH)

Delta kin = best IMBH minus best no-IMBH (negative favours the IMBH models):

| pack | HST stars | Delta kin | HST | Gaia | MUSE | RVS | HST <10 | 10-30 | 30-100 | 100-300 | >300 | best IMBH / no-IMBH |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prod (all mags) | 610,846 | +98.2 | +115.9 | -4.7 | -11.0 | -2.0 | 0.0 | +20.4 | +37.0 | +53.4 | +5.1 | 027_004 / 026_006 |
| bright18 (merged mags) | 54,826 | -31.9 | -5.1 | -14.0 | -11.9 | -0.9 | -0.6 | +0.9 | +1.5 | -8.6 | +1.8 | 022_002 / 027_009 |
| **cut18.5** | **102,465** | **-31.6** | **-2.8** | **-15.7** | **-12.6** | **-0.6** | **-0.7** | **+3.2** | **+4.0** | **-8.7** | **-0.6** | 022_002 / 027_009 |
| cut19.0 | 160,353 | -37.6 | -6.9 | -17.0 | -12.7 | -0.9 | -1.4 | +5.0 | +7.3 | -16.3 | -1.4 | 022_002 / 027_009 |

HST kinchi2 of the best IMBH model: 2,370 (bright18), 3,312 (cut18.5), 4,287 (cut19.0), 8,756-8,872 (prod).

Interpretation:
- **The production IMBH penalty is the magnitude mix.** Every cut at or brighter than 19.0 removes it: Delta kin goes
  from +98 to -32/-38, the HST term from +116 to -3/-7, and the 30-300" shells together from +90.4 in prod to -4.7
  (cut18.5), -7.2 (bright18) and -9.0 (cut19.0). The same two models are best in all three cut packs, so the
  ranking is stable across cuts, unlike prod (different best pair).
- **cut18.5 reproduces bright18 with 1.9x the stars:** Delta kin -31.6 vs -31.9, HST -2.8 vs -5.1, shells within
  ~3 chi2. So the bright18 result is not a small-sample artefact, and the ~4,100 stars bright18 lost to missing
  merged.parquet magnitudes, plus its 42 fallback apertures, did not drive it.
- **cut18.5 vs cut19.0.** The predicted bias chi2 rises from 1.7 to 11.4 (raw; shape 0.07 to 0.41). The realised
  Delta moves by -5.9 overall and -4.2 in HST, with the shells moving in opposite directions (10-100" +5.0,
  100-300" -7.6). That is consistent with statistical change from 57% more stars (chi2 differences grow roughly
  with N), and the test cannot separate a residual bias of that size from noise; the predicted bias at 19.0 is a
  ~0.4% mean offset which, against bright MUSE/Gaia, should show up in the mass normalisation rather than in the
  IMBH contrast. Nothing in the re-solves contradicts the prediction, and nothing confirms it at the chi2 ~ 10 level.
- **Size check of the chi2 approximation.** The predicted all-star bias chi2 (2,043 raw, 17 shape) is a per-pack
  total, not a model difference, so it is not directly comparable with Delta kin. Its ordering is consistent with the
  realised Delta (prod >> cuts), and the realised IMBH contrast shift (+130 between prod and cut18.5) is far above
  the residual predicted for cut18.5.
- **Adopted for the bright-star HST variant: F814W < 18.5 from the photometry-file magnitudes (cut18.5).** The
  Paper 1 baseline remains the standard pack (CLAUDE.md, paper scope); this doc says the all-magnitude pack carries a
  measured mass-dependent bias that changes the IMBH contrast by ~130 chi2, so the choice of baseline must be made
  with that in view (decision for the user).

## Not checked

- Completeness: the density comparison and the per-aperture mix are of the HQ-selected sample, not corrected.
- The mass scale (single MIST isochrone, empirical turnoff shift 0.22 mag beyond nominal).
- Whether the chi2 approximation (Gaussian Fisher information per aperture) matches DYNAMITE's histogram chi2 in size;
  the re-solves test it only by ordering (section "Verification result").
- The re-solves use 20 frozen Grid v3 models (no re-gridding); a full grid on cut18.5 is not run.
- Literature eta values (Haeberle+25 body, Watkins+22).
