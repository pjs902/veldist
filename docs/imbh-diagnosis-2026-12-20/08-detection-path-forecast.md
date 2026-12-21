> **Scope note (user, 2026-12-20):** no significant acceleration fits exist beyond the 7 fast stars, so option (v) is not available for Paper 1; the fast stars (with their accelerations) and the central high-velocity tail are the point-mass probes.

# 08 — Detection path for the IMBH: information forecast (2026-12-21)

Question: what is the most powerful principled way to measure M_BH (and separate a point mass from a compact dark
cluster) with the oMEGACat HST proper motions inside a veldist-based Paper 1? Nothing was launched or committed; all
numbers below were computed with short foreground runs on astro-node-12 (each < 3 min, <= 8 threads).

Code: `experiments/fitstat/imbh_diag/forecast/` (= `$W/dr4std/imbh_diag/forecast/`): `prep_stars.py` (star table from
`addback_ell/data/astrometry.fits`, HQ mask, Test-3 quality mask, Häberle+24 astrometric cuts "qa", production aperture
map), `jeans_df.py` (spherical anisotropic Jeans with a free-form dark profile; isotropic Eddington DF),
`forecast.py` (stages truth / bulk / df / acc), `run_forecast.sh` (reruns everything, ~6 min). Results: `results/fc_*.json`.

## Method (what the numbers mean)

- **Mass model.** MGE light (production `mge.ecsv`, circularised) times Υ, a point mass, and a **free-form dark profile**:
  seven Plummer shells, a = 0.1, 0.2, 0.4 … 6.4 pc (3.75″–240″), masses free and non-negative. A compact dark cluster
  (a = 0.1–0.2 pc) and the extended sBH-like mass are therefore both in the nuisance space. Anisotropy β(r) is free
  at four nodes (3″, 15″, 60″, 200″). The Jeans σ² is linear in the mass at fixed β, so the fits are NNLS inside a
  4-D Nelder–Mead over β.
- **Truth.** Fit of the HQ ring profile (σ_R, σ_T in 11 rings, 0–200″) with M_BH = 4.5e4 fixed: χ² = 16.6 for 22 points;
  β(3″) = −0.85 (strongly tangential), β(15″, 60″, 200″) = 0.09, −0.07, 0.24.
- **Likelihood.** Per-star Gaussian PM likelihood with the real per-star errors. The data options group stars as
  the pipeline would (one σ² per group and component). Outputs are the Fisher σ(log10 M_BH) marginalised over all
  nuisances, and the Asimov Δχ² (Fisher metric) between the 4.5e4 point mass and the best alternative with no point mass.
  "free dark" lets every dark shell, Υ and β refit. "dark 0.2 pc" adds 4.5e4 to the 0.2 pc shell; the others refit.
- **Systematic floor.** Two forms. (a) A per-shell additive σ offset (shells 0–3, 3–10, 10–30, 30–100, 100–200″) with
  prior width s. (b) A per-shell temperature τ_k = 1 + s²/σ²_stat,k.
- Outside 30″, 10% of stars are used with weight 10 (unbiased in expectation). All forecast numbers are expectations,
  not fits to data, except where marked *observed*.

## Ranked table

σ(log10 M) is at M_BH = 4.5e4. Bulk rows have the dark profile free (realistic) and s = 0 / 0.4 km/s.

| rank | option | σ(log10 M_BH) | point vs extended Δχ² | pipeline cost | main risks |
|---|---|---|---|---|---|
| 1 | (v) statistical accelerations, all stars < 5″ of the HB26 position (638 qa stars) | 0.22 now; 0.065 at ½ errors; 0.026 at ¼ errors | 6.8 / 18.8 / 52 | data: high (epoch-level quadratic fits from the oMEGACat team; not in the public catalogue). Code: low (post-hoc term, `forecast.py acc`) | error model and outliers of the quadratic fits; centre and LOS-depth prior (tracer cusp); only ~10–30 stars carry the signal |
| 2 | (vi) fast-star escape/boundness plus Keplerian fits (HB26) | ≈ 0.09 (HB26 posterior, +1.2/−0.7e4) | the 0.2 pc dark cluster has v_esc ≈ 82 km/s < A (115), C (98): excluded unless both are contaminants (P = 0.0026, Häberle+24) | exists in Paper 1 (post hoc) | membership of A and C (both fail HQ); LOS velocities unknown for most |
| 3 | (iii)+(iv) qa sample with the high-velocity tail: R < 3″, v2D > 60 / 70 km/s (isotropic DF, + field 0.0026 arcsec⁻²) | DF shape gives 1.5× the σ-only information on ln M at fixed nuisances | Asimov 20.7 / 29.5. *Observed* (qa): 8 / 4 stars vs μ_point 12.3 / 6.6 and μ_dark 2.4 / 0.3, Δχ² = 6.6 / 12.7 for the point mass | medium: velocity grid > ±83 km/s (A, C are off-grid now), contaminant/outlier mixture, central bins in the pack and orbit library | anisotropy (isotropic DF only); tracer cusp; contaminants; non-HQ astrometry |
| 4 | (iv) R/T separated, qa, rings of 150 stars (star-level limit in brackets) | 0.90 / 0.94 (0.68 / 0.70) | free dark 1.5 (1.6); dark 0.2 pc 4.0 (4.2) | medium: new central apertures need new orbit libraries (~6.5 core-h per model, doc 01) | population offsets (below) |
| 5 | (iii) qa sample, rings of 150, sky components | 1.01 / 1.03 | 0.3 / 1.2 | pack rebuild (Test-3 tooling) + new libraries | qa is 0.7–1.6 km/s hotter than HQ at R > 20″ |
| 6 | (ii) HQ, rings of 150 inside 20″ | 1.77 / 1.89 | 0.1 / 0.7 | as (iv) | — |
| 7 | (i) production apertures (2 inside 10″) | 15.5 / 16.7 (unconstrained) | 0.2 / 0.9 | none | — |

Combining (v) with the best bulk option leaves (v) unchanged: 0.208, 0.065 and 0.026 dex.

## What drives the bulk numbers

- **Template rigidity, not data, makes the bulk look decisive.** With the dark shell masses fixed (Grid-v3-like single
  template), the same data give σ(log10 M) = 0.021–0.029 dex. The M_BH information is then spread over all radii:
  leaving out any one shell changes σ by < 1.6×. That is the regime where Grid v3 finds +100–150. Once the dark profile
  is free, M_BH correlates at −0.8 with the 0.1 pc dark shell, and σ(log10 M) is 0.7–16 dex.
- **Systematic floor.** An offset nuisance of 0.4 km/s per shell barely changes either case (rigid 0.021 → 0.035). A
  temperature with s = 0.4 km/s does change it. For star-level qa, τ_k is 1.3, 4.2, 30, 330 and 360 (0–3, 3–10,
  10–30, 30–100, 100–200″). The rigid-template σ then rises from 0.021 to 0.165 dex (0.029 → 0.24 for the production
  apertures). The Grid v3 Δχ² of +108 at 30–300″ would fall to ≈ 0.3. The central shells keep τ ≈ 1. That is the
  sense in which the central data dominate M_BH, but they do not constrain it on their own.
- **Anisotropy is the main degeneracy for σ-based discrimination.** With β fixed isotropic, the Gaussian star-level
  Δχ² against the 0.2 pc cluster is 19.7. With β free, it is 1.6–4.2.
- **Physical constraint (verified numerically).** An isotropic, cored tracer around a 4.5e4 point mass has f < 0. The
  cored MGE (inner σ ≥ 2″) gives up to 1.7–2× excess density at 0.3–1″ when f is clipped. Tremaine+94 require
  γ ≥ 1/2 inside r_infl ≈ 13″. So the IMBH model needs either a light cusp inside ~13″ or a tangential core, as the
  truth fit (β(3″) = −0.85) shows. The DF numbers above use ν × (1 + (13″/r)^0.6). That tracer recovers ν to ≤ 6% and
  the Jeans σ to ≤ 0.2 km/s. With a 1″ cusp (which is not self-consistent: ν is over-recovered ×1.7 at 1″), the
  Asimov tail Δχ² changes by ≤ 25% and the observed values by up to ×1.7, in the point mass's favour.

## Observed (data) checks in the same toy

- HQ rings, free-form dark + free β: χ²(M_BH) = 14.9, 11.7, 11.9, 12.5, 16.6, 35.3, 86.3 at 0, 1, 2, 3, 4.5, 6 and 8e4.
  The bulk gives an upper limit (≥ 6e4 is excluded) and a mild +4.9 against 4.5e4. It does not give a measurement.
  For qa, 4.5e4 is +8.4 above the best (2e4), but χ²/N = 78/22, so the scaled value is ≈ +2.4.
- **Population/selection offsets (qa − HQ, σ_R / σ_T in km/s).** 20–30″: +0.9 / +0.7. 30–50″: +0.8 / +1.0. 50–80″:
  +1.1 / +0.9. 80–120″: +0.9 / +1.2. 120–200″: +1.6 / +1.6. The statistical errors there are 0.03–0.18. This
  calibrates s ≈ 0.4–1 km/s, as in Test 3.
- Escape lower limits (2D speed, R from the HB26 position as r): star A needs M ≥ 1.6e4 and C needs ≥ 1.0e4.
- **Accelerations available.** The oMEGACat catalogue has no acceleration columns (checked: `astrometry.fits` has 38
  columns, all linear). Häberle+24 (Ext. Data Table 1) give accelerations for the 7 fast stars only (σ_a 0.004–0.03
  mas yr⁻², all within 3σ of zero). My per-star estimate σ_a ≈ 2√15 σ_pm/T (uniform epochs, T ≈ 20.6 yr) gives
  0.005–0.022 for them, consistent with that range. Within 5″ of the HB26 position there are 357 HQ and 638 qa stars;
  only 10–11 have a z = 0 acceleration above 3σ_a now, and 23–29 would at ½ errors. Platais+23's acceleration catalogue
  is not public.

## Recommended plan

1. **Paper 1 (now).** Take the M_BH measurement from the fast stars: the escape term plus the HB26-style Keplerian
   likelihood (σ ≈ 0.09 dex). Use the bulk only for the extended mass and as an upper limit (M_BH ≲ 6e4). Decouple the
   inner dark mass from the sBH template (free inner shells, or two templates; Test 2/X tooling). Apply the per-shell
   temperature τ_k with s calibrated from HQ/qa and other data splits, so template coupling at 30–300″ cannot veto the
   IMBH.
2. **Point vs extended (Paper 1 or a short follow-up).** Fit the central < 3–10″ qa sample, fast stars included, with
   an extended veldist grid (±150 km/s), a contaminant mixture (0.0026 arcsec⁻² plus a 1e-3 outlier floor) and a
   tail-aware likelihood. Forecast Δχ² ≈ 20–30. The observed counts already favour the point mass by 6.6–12.7 in this
   toy. Fine central bins alone ((ii)) give Δχ² < 1: do not build them for their own sake.
3. **Direct mass measurement.** Ask the oMEGACat team (Häberle) for quadratic-motion fits (a_x, a_y, σ_a, epoch
   covariance) for all stars within 5″. Add the statistical acceleration likelihood as a post-hoc term (`forecast.py
   acc`): ≈ 0.22 dex now, independent of membership, anisotropy and dark-profile shape. A new HST/JWST epoch (T → 25
   yr) is worth about ×0.6 in σ_a, which gives ≈ 0.07–0.1 dex.

## Launch

Nothing needs launching; all stages have run. To reproduce:
`printf '%s\n' "bash $W/dr4std/imbh_diag/forecast/run_forecast.sh" | ssh astro-node-1X "$W/launch.sh imbh_forecast"`.
It uses ≤ 10 threads and a few GB, and takes ~6 min. Read `results/fc_*.json`.

## Not checked / caveats

- Spherical toy, not DYNAMITE: no flattening, rotation or orbit-library effects.
- The isotropic DF does not cover the tangential truth fit, so the tail and shape numbers carry anisotropy risk.
- Fisher numbers above ~0.3 dex are only "unconstrained" indicators.
- The acceleration likelihood assumes the BH position is known (HB26) and a cored tracer for p(z|R), which is
  conservative. The σ_a model is uniform epochs, so the real epoch distribution may differ by ×2. The ×0.5 and ×0.25
  rows bracket this.
- Dark-cluster survival was not modelled. A 4.5e4 Msun cluster at 0.1–0.2 pc has t_rh ≈ 0.2–0.5 Myr for 10 Msun BHs
  and ≈ 4 Myr for 1 Msun remnants (my estimate, Spitzer formula), so it should evaporate well within a Hubble time
  (Maoz 1998 argument). This is a physical prior that would by itself favour the point
  mass; it was not used in the numbers above.
- Test-3 Δχ² swings and the 1° viewing-angle sensitivity were not turned into s per shell. The qa − HQ ring offsets
  stand in for them.
