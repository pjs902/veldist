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


## 6. Test suite: why F814W < 18.5 is the baseline (user decision 2026-12-21)

The user adopted the F814W < 18.5 HST pack (cut18.5) as the Paper 1 baseline and asked for tests that show why. Each
test states its prediction before the result. Code: `equipartition/tests_data.py` (T1-T3, the bias predictions for
T4-T6, and the follow-ups T1b/T3b), `build_t3_pack.py` variants `faint19.5`, `nmatch18.5_s<k>`, `rescale` (T4-T6),
`equipartition/run_tests.sh`. Results: `equipartition/node_out/tests_data.json` (job `eqtests_data_n13`; the run
took 42 s, plausible because it reuses the measured eta(R) and fits only ~60 groups with vectorised likelihoods).

### Data level (no dynamical model)

**T1, above-turnoff null.** F814W < 16 (RGB, median mass 0.786) vs 16-17.5 (SGB and turnoff, 0.775), per annulus,
same profile-scaled ML fit. *Prediction:* ratio = 1 within errors (eta = 0.09 gives 0.999). A PM systematic that grows
with magnitude at the rate of the main-sequence trend (~1%/mag) would instead give ~0.98.
*Result* (figure `20-figs/fig20_t1_turnoff_null`): every annulus is consistent with 1 (chi2 = 10.6 for 12 points
against the prediction), but the pooled mean is ln ratio = -0.020 +- 0.008: the giants are 2.0% colder at 2.5 sigma.
This test therefore does not exclude a ~1%/mag magnitude systematic on its own. Two candidate explanations that are not
PM systematics: blue/extreme HB stars (0.5-0.65 Msun after RGB mass loss) sit at F814W 16-18 in the 16-17.5 group,
and blends. *Follow-up T1b* (job `eqtests_followup_n13`, `node_out/tests_followup.json`, figure
`fig20_t1b_t3b` panel a): the same split restricted to +-0.08 mag of the F606W-F814W ridge (16,279 of 30,186 stars
kept; removes HB stars and blends). *Prediction:* the gap closes if contamination caused it. *Result:* it does not close:
pooled -2.3 +- 1.1% (chi2 vs 1 = 12.9 / 12). So stars brighter than F814W 16 (median 15.4) are ~2% colder than those at
16-17.5 (median 17.1) at the same mass. Possible causes, not separated here: a magnitude-dependent PM systematic at the
bright end (giants approach saturation in some exposures), or a real kinematic difference of the giants. Either way its
size in the baseline is negligible: stars brighter than 16 are ~5% of the cut18.5 sample at 30-200", so a 2% offset of
theirs moves the cut18.5 dispersion by ~0.1%, below the section-4 threshold. It does not affect the faint-star
excess either, which grows smoothly with mass from 17.5 to 23 (section 1) and is predicted aperture by aperture (T2).
T1 is therefore reported as a partial pass: it does not by itself exclude magnitude systematics, but T2, T3b and the
error-split test bound any such term well below the equipartition signal at the magnitudes the cut removes. Independent evidence against a magnitude systematic is already in section 1: at fixed magnitude
the low-error and high-error halves agree to 0.18 +- 0.19%, and errors x1.3 move eta(100") by only 0.004.

**T2, aperture-level prediction vs observation.** For each of the 1,406 production HST apertures: the veldist moment
shift of the all-magnitude pack minus the cut18.5 pack, read from the two built histograms (sigma_R, sigma_T, mean
rotation; no new fits), against the shift predicted from eta_R(R), eta_T(R), the measured faint-star rotation excess
and the aperture's own star list. Single apertures are noise-dominated (~8% per aperture against a ~3% signal), so the
test uses the means in 9 radial bins with errors from the aperture scatter. *Prediction:* slope 1, chi2/dof ~ 1.
*Result* (figure `fig20_t2_aperture_shift`):

| quantity | realised shift (30-300") | predicted | chi2 / dof | slope realised on predicted |
|---|---|---|---|---|
| sigma_R | +1.9 to +2.6% | +1.9 to +2.3% | 6.6 / 9 | 1.06 +- 0.09 |
| sigma_T | +2.1 to +3.4% | +2.9 to +3.3% | 15.6 / 9 | 0.86 +- 0.06 |
| rotation | -0.02 to +0.55 km/s | -0.10 to +0.29 km/s | 17.8 / 9 | 0.10 +- 0.30 |

The dispersion shifts are predicted in size and radial shape from the star-level eta alone: radial exactly, tangential
to 14% (the 200-300" bin, +2.1 +- 0.4% realised vs +3.3% predicted, carries most of the chi2). The rotation prediction
fails (realised shift consistent with 0 except one bin, +0.55 +- 0.21 km/s at 30-50"), so the faint-star rotation excess
of section 1 (0.2-0.6 km/s) is not detectable in the packs; the IMBH contrast is driven by the dispersions.

**T3, cross-dataset (HST vs Gaia).** Star-level, profile-scaled ML dispersions of HST all-magnitude, HST cut18.5 and
Gaia DR4 (the production Gaia PM input `veldist_input_dr4.csv` with the `rebuild_gaia_pm_gg` transform; star-level
fits, not the Gaia veldist pack) at 300-600". *Prediction:* cut18.5 / Gaia = 1, all / Gaia ~ 1.03.
*Result* (figure `fig20_t3_hst_vs_gaia`): **not a test as run.** The HST footprint ends near 380", so only 300-340" has
usable HST bright stars (1,966 at F814W < 18.5, 351 Gaia); at 340-380" HST cut18.5 has 10 stars (errors +-0.23). At
300-340" both HST samples are 5.3-5.8% hotter than Gaia with +-4% errors, so the predicted 3% difference between them
is below the noise (the common HST/Gaia offset is 1.3 sigma and also not significant).
*Follow-up T3b:* the Gaia input also holds ~3,600 stars inside 300" (median G 15-17, i.e. giants and SGB,
F814W ~ 14.5-16.5; these are not in the production Gaia pack, which starts at 300"). T3b compares HST F814W < 17.5
(mass-matched to Gaia), HST cut18.5 and HST all against Gaia in 30-100, 100-200 and 200-340" (1,089 / 1,705 / 1,133 Gaia
stars). *Prediction:* HST < 17.5 / Gaia = 1, cut18.5 / Gaia = 1.00, all / Gaia = 1.025-1.03.
*Result* (figure `fig20_t1b_t3b` panel b; ln ratio in %, mean of R and T, per annulus 30-100 / 100-200 / 200-340, then
pooled over annuli and components):

| HST sample | 30-100" | 100-200" | 200-340" | pooled |
|---|---|---|---|---|
| F814W < 17.5 | -0.6 | -1.8 | +0.6 | -0.7 +- 0.9 |
| F814W < 18.5 (baseline) | +0.4 | -1.1 | +0.8 | -0.1 +- 0.9 |
| all magnitudes | +2.8 | +1.5 | +3.4 | +2.5 +- 0.9 |

The prediction holds: the bright HST samples agree with Gaia to 1% and the all-magnitude sample is 2.5 +- 0.9% hotter
(2.8 sigma), as predicted. The three HST rows share the Gaia sample, so their differences are not independent of each
other (the all-minus-cut difference is the T2 quantity); the independent content of T3b is that cut18.5 matches an
external bright tracer. Caveats: inside 200" the Gaia errors are large (median 6.2-6.6 km/s against sigma ~ 15-20 km/s),
so the Gaia dispersion there depends on its error calibration (a 10% error mis-scale moves it by ~1.5%); at 200-340" the
errors are 2.3 km/s, and there alone the three samples give +0.6 +- 1.7%, +0.8 +- 1.6% and +3.4 +- 1.6% (F814W < 17.5,
cut18.5, all; R and T pooled). Gaia DR4 astrometry inside 300" is crowding-affected and not used in the production Gaia pack; the
production per-bin error rescaling (`inv/pm/errscale_per_bin.csv`) is not applied here.

### Model level (re-solve the same 20 frozen Grid v3 models)

Predicted bias chi2 for each pack, computed with the section-4 machinery before any re-solve
(`tests_data.json` key `P`):

| pack | stars | bias chi2 raw | shape | mean sigma bias |
|---|---|---|---|---|
| prod (all magnitudes) | 610,846 | 2,043 | 17.3 | 2.9% |
| T4 faint19.5 (F814W >= 19.5) | 382,329 | 2,673 | 17.2 | 4.2% |
| T5 nmatch18.5 (prod subsampled to cut18.5 counts) | 102,465 | 333 | 3.1 | 2.8% |
| T6 rescale (all stars, v x (m/m_ref)^eta) | 610,846 | eta uncertainty only: shape 0.07-3.3 (16-84%) | | ~0 |
| cut18.5 (baseline) | 102,465 | 1.7 | 0.07 | 0.2% |

- **T4 dose-response.** *Prediction:* Delta(best IMBH - best no-IMBH) more positive than production per star (raw bias
  chi2 per star 7.0e-3 vs 3.3e-3), with the HST 30-300" shells driving it; in absolute terms at least comparable to +98.
- **T5 N-matched random control.** *Prediction:* Delta stays positive, about +98 x 0.17 ~ +15 plus noise, not -32.
  The sign flip is then not a sample-size effect.
- **T6 causal all-star test.** *Prediction:* Delta moves from +98 to near the cut18.5 value (-31.6) with all 611k
  stars, within the eta-uncertainty residual. A test, not a baseline.
Results (`t3_pack_nomember/results/compare_t3.json`; all packs built with 0 fallback apertures and pass their parity
thresholds; the prod re-solve control reproduces the original kinchi2 exactly). Delta = best IMBH minus best no-IMBH:

| pack | stars | Delta kin | HST | Gaia | MUSE | HST 10-30 / 30-100 / 100-300 | best IMBH / no-IMBH |
|---|---|---|---|---|---|---|---|
| prod | 610,846 | +98.2 | +115.9 | -4.7 | -11.0 | +20.4 / +37.0 / +53.4 | 027_004 / 026_006 |
| cut18.5 (baseline) | 102,465 | -31.6 | -2.8 | -15.7 | -12.6 | +3.2 / +4.0 / -8.7 | 022_002 / 027_009 |
| T4 faint19.5 | 382,329 | +42.5 | +36.4 | -5.4 | +11.5 | -0.3 / +1.1 / +35.0 | 024_003 / 026_007 |
| T5 nmatch18.5_s1 | 102,465 | -6.5 | +19.1 | -25.8 | +0.6 | +0.8 / +8.6 / +10.0 | 022_002 / 026_007 |
| T5 nmatch18.5_s2 | 102,465 | -8.4 | +16.8 | -25.9 | +1.0 | +1.0 / +6.6 / +10.2 | 022_002 / 026_007 |
| T6 rescale | 610,846 | -80.2 | -0.1 | -42.6 | -33.2 | +26.6 / +23.7 / -44.5 | 022_002 / 026_006 |

HST kinchi2 of the same model under two packs (paired over all 20 models, not pre-registered, added because it is the
most direct goodness-of-fit comparison available):
- nmatch18.5_s1 minus cut18.5, same star count in every aperture: median **+197** (range +181 to +222; IMBH models +199,
  no-IMBH +195) for seed 1 and **+145** (range +127 to +165; +146 / +138) for seed 2. Seed 2 minus seed 1 is -56, nearly
  the same in all models (-57 to -50): the choice of random subset shifts the absolute HST chi2 by ~50 in common, so the
  20 models are not 20 independent confirmations, and two seeds only roughly measure that scatter. The predicted bias chi2 of the all-magnitude mix at cut18.5 counts was 333 raw / 3.1 shape (table above); the
  realised penalty lies between, as expected when the joint solve absorbs part of the mean offset. Every one of the 20
  models fits the bright subset better than either random subset of the same size.
- rescale minus prod (all stars both): median **+768** (range +513 to +982): the rescaled pack fits every model worse.

Assessment against the stated predictions:
- **T4 (dose-response): partly confirmed.** Prediction: Delta more positive than production per star, driven by HST
  30-300". Sign and location hold: the faint-only pack penalises the IMBH again (+42.5), with the HST penalty in the
  100-300" shell (+35.0 of +36.4). The size does not: per star the contrast is 1.1e-4 against 1.6e-4 for production, not
  larger, and the best pair changes. The bias-chi2 bookkeeping (2,673 vs 2,043) does not translate linearly into the IMBH
  contrast; faint stars carry larger errors and the MUSE term changes sign (+11.5), so the joint solution moves too.
- **T5 (N-matched control): confirmed for HST in both seeds, not for the total.** Prediction: Delta stays positive at about
  +98 x 0.17 ~ +15. The HST term is +19.1 (seed 1) and +16.8 (seed 2), matching the scaled production HST penalty (+115.9 x 0.168 = +19.5) and far
  from the cut18.5 value (-2.8) at identical star counts. The total is -6.5 / -8.4 because the Gaia term moves to -25.8 / -25.9 and the
  best no-IMBH model changes (026_007 instead of 027_009). So the HST-level sign flip is not a sample-size effect, but
  part of the total-Delta flip is: with 17% of the HST stars, the Gaia and MUSE preference for the IMBH models carries
  more weight. The prediction that the total stays positive fails in both seeds. The two seeds differ by 2.2 (HST) and
  1.8 (total), so the contrast is insensitive to which random stars are drawn (two seeds, both drawn from the same parent
  sample). The change of best no-IMBH model does not drive the HST result: for 022_002 minus 027_009 (the cut18.5 best
  pair) HST is +17.2 / +17.0 in the two seeds and -2.8 in cut18.5; for 022_002 minus 026_007 it is +19.1 / +16.8 and
  -12.3 (post hoc check).
- **T6 (rescale): not confirmed.** Prediction: Delta near -31.6 with all stars, within the eta-uncertainty residual
  (shape chi2 <= 3.3). Result: Delta = -80.2, overshooting; the HST total is ~0 but its shells swing by +27 / +24 / -45,
  Gaia and MUSE move by -43 / -33, and HST kinchi2 is worse than production by +513 to +982 in every model. The rescaled data are
  not "cut18.5 with more stars": a single power law in mass with one eta(R), applied star by star to 611k stars, leaves
  residual structure far above the predicted residual, i.e. the residual estimate of section 4 (which propagated only the
  eta(R) fit errors) is too small. T6 confirms that the IMBH contrast moves by tens of chi2 under percent-level changes of
  the HST dispersions, and that a mass-dependent rescaling is not a usable alternative to the cut. It does not by itself
  confirm the causal chain.

Summary of the suite: the case for cut18.5 rests on T2 (the pack-level dispersion shifts are the predicted equipartition
shifts, aperture by aperture), T3b (cut18.5 matches Gaia, all-magnitude is 2.5% hotter), T5 (at equal star count the HST
IMBH penalty is +17 to +19 for random stars and -3 for bright stars, and the bright subset fits every model better, by
~145-197 in the median) and
T4 (removing the bright stars brings the penalty back, in the same 100-300" shell). T1 is a partial pass (2% offset of
the giants, negligible for the baseline) and T6 fails as a causal test. The tracer density for the bright sample is
treated separately in doc 21 (`21-bright-tracer-density.md`).

## Not checked

- Completeness: the density comparison and the per-aperture mix are of the HQ-selected sample, not corrected.
- The mass scale (single MIST isochrone, empirical turnoff shift 0.22 mag beyond nominal).
- Whether the chi2 approximation (Gaussian Fisher information per aperture) matches DYNAMITE's histogram chi2 in size;
  the re-solves test it only by ordering (section "Verification result").
- The re-solves use 20 frozen Grid v3 models (no re-gridding); a full grid on cut18.5 is not run.
- Literature eta values (Haeberle+25 body, Watkins+22).
