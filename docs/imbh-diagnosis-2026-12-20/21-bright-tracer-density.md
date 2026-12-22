# 21. A tracer density for the bright kinematic sample (2026-12-21)

Code: `experiments/fitstat/imbh_diag/bright_tracer/` (= `$W/dr4std/imbh_diag/bright_tracer/`):
`measure_bright_density.py` (density, completeness, shape, kinematics, Jeans, bright MGE), `plot_bright_tracer.py`,
`make_bright_config.py` (DYNAMITE decoupling + verification), `resolve_bright.py` + `compare_bright.py` (20 frozen
Grid v3 models), driver `run_bright_tracer.sh measure|prep|resolve|compare`. Figures: `21-figs/`.

Node jobs: `bt21_measure_n11` (first run: footprint bug, see Results 1), `bt21_measprep2_n11` (measure + prep),
`bt21_resolve_11` (20 re-solves). Numbers: `bright_tracer/node_out/{bright_results,verify,compare_bright}.json`; bright
MGEs `bright_tracer/node_out/mge/`.

**Summary.** (1) Bright stars (F814W < 18.5) are complete to >= 95-99% wherever they can be checked and are 1.25-1.33x
above the DYNAMITE MGE inside 100" (normalised at 200-350"). (2) Most of that excess is not a bright-star property: every
magnitude group from F814W < 17 to 21-22 shows 1.1-1.4x, HST counts follow the JWST profile within ~4% inside 150", and
all groups fall to ~0.9 of the MGE at 250-350". It is the shape of the MGE at 150-350", where it switches from JWST to
completeness-corrected Gaia counts. (3) The genuine bright-vs-faint term is a few per cent (2-8% between 10-100" and
100-150"), of the size the mass-segregation Jeans prediction gives. (4) DYNAMITE already separates tracer and potential
(`mge_lum` vs `mge_pot`), verified byte-for-byte. (5) With the HST-fitted bright tracer on frozen Grid v3 potentials,
every model gets worse (+70 to +227 kinchi2: HST +190 to +301, MUSE -74 to -116), and the IMBH contrast moves from -31.6 to
+21.0. The contrast is sensitive at the ~50 chi2 level to how the tracer is built at 100-350"; this frozen-potential test
cannot say which tracer is right. Next step (below): refit the MGE at 150-350" from HST counts for both potential and
tracer, then a tracer that carries only the segregation ratio.

## Question

Doc 20 adopted the F814W < 18.5 HST pack for the bright-star HST variant and found that, normalised at 100-300", stars
with F814W < 17.5 are 1.27-1.34x above the DYNAMITE MGE inside 100", 19-21 follows it and 21-23 falls to 0.27-0.5.
In DYNAMITE the tracer density sets which orbits populate each aperture. If the kinematic sample (bright stars) is
more concentrated than the MGE, a single-tracer model is fitting bright-star kinematics with the wrong tracer. Is the
difference real, why, and how should the tracer be changed without changing the potential?

## Provenance of the current MGE (`pack_v2_gg_floor/mge.ecsv`)

- 14 Gaussians (sigma 2.0-1773"), "dr4_floor2 variant" of the numdens Refit (`omegaCen/numdens/mge/README.md`;
  file comments). L(<R) agrees with `numdens/mge/products/mge_direct_refit.ecsv` within 0.1%.
- Radial inputs: **JWST** completeness-corrected counts, "mag < 22", R <= 150" (collaborator's profile
  `numdens/data/profile_2arcsec_circular_mag22.fits`; NIRCam F115W/F200W, the filter of the cut is not recorded).
  **Gaia** member counts (VB21 sector points, re-levelled to DR4 in `dr4_gaia_inputs.py`): **G < 18 only inside
  800"** (rmin 200"), all members G < 20 beyond 800", and an S8 table at 1200-4800" (G < 20). Units: DECam r.
- Shape inputs: oMEGACat HST b/a at 72-265" (S12) and Gaia member b/a at 434-2009"; the 5 inner Gaussians are round
  by assumption (inside ~70" the shape is set by a q(sigma) prior).
- So the MGE is two tracers: a faint-inclusive population inside ~150" (F115W or F200W < 22 is F814W ~22.5-23.5 on
  the main sequence, i.e. ~0.25-0.35 Msun) joined to a bright one (G < 18, F814W ~17.6) at 200-800". The kinematic
  data (MUSE, Gaia, HST cut18.5) are all bright: MUSE 91% at F814W < 17.5, Gaia G 5/50/95% = 14.5/17.9/19.0 (doc 20).

## DYNAMITE design: tracer and potential are already separate (task 3)

Read in `$W/dynamite-prod` (95bff4e):

- `TriaxialVisibleComponent` takes two MGE files, `mge_pot` and `mge_lum` (`config_reader.py` l.453-471).
- `mge_pot` (x ml, plus the StellarBlackHolesMGE / seg Gaussians) is written to `parameters_pot.in`
  (`orblib.py` l.738-815). `orbstart.in` and the orbit integrator read only `parameters_pot.in`; `parameters_lum.in`
  is read only by the legacy `triaxmass`/`triaxmassbin` (LegacyWeightSolver, not used).
- `mge_lum` feeds every tracer constraint of the production solver: projected aperture masses
  (`mass_aper.ecsv`, `config_reader.py` l.759-762), intrinsic masses on the polar grid and in radial shells
  (`mass_qgrid.ecsv`, `mass_radmass.ecsv`, written per orbit library by `mges.get_intrinsic_masses`, `orblib.py`
  l.316-327), hence also the `shell_plus_outer_polar` mass rows and the `pearson_kl_mrad` regulariser. All are
  normalised by the MGE total (`mges.py` l.91-92, `_intrin_spher_gl`), so only the shape of `mge_lum` matters.
- The total stellar mass and `qobs` (the viewing-angle domain) come from `mge_pot` (`physical_system.py` l.631-672).
- Grid v3 sets `mge_pot: mge.ecsv` and `mge_lum: mge.ecsv`.

**Principled option:** keep `mge_pot: mge.ecsv` (mass: dominated by fainter stars and remnants, plus the dark
components) and set `mge_lum` to a bright-star MGE. Nothing else changes: same potential (byte-identical
`parameters_pot.in`), same orbits, so existing orbit libraries remain valid; only the mass constraints are recomputed.
The StellarBlackHolesMGE route (potential = ml x bright MGE + a potential-only difference component) is not needed and
would be worse: the difference MGE would have to be positive everywhere (it is not, the bright MGE is more
concentrated) and would couple the potential to the tracer fit.

Constraints on the bright MGE: (i) its q values must stay >= min q of `mge_pot` (0.766), because the viewing angles
come from `mge_pot` and every `mge_lum` Gaussian is deprojected with them; the bright MGE uses the current sigma/q set
plus six added Gaussians with q interpolated in log sigma, so this holds by construction; (ii) the outer edge of the
intrinsic grid uses max(sigma of mge_lum) x 10 only if that exceeds 100 x 10^logrmax (it does not).

**Config change for Grid v5** (proposed, not applied to `paper1_grid_v5/make_configs.py`, which belongs to the grid
work): add the cut18.5 pack to `PACKS` and a `--tracer {mge,bright18.5}` option that copies
`bright_tracer/mge/mge_bright18.5.ecsv` into the input dir and sets `sc["stars"]["mge_lum"]` to it (tag suffix
`_btr`); `mge_pot` untouched.

**Verification** (`make_bright_config.py`, for the best IMBH and no-IMBH models of the cut18.5 re-solve; asserts):
`parameters_pot.in` byte-identical between `mge_lum = mge.ecsv` and `mge_lum = mge_bright18.5.ecsv`;
`parameters_lum.in` differs and equals the bright MGE; enclosed potential mass identical; cumulative intrinsic tracer
mass and per-aperture masses change as intended. Result in Results 4.

## Tests and their predictions (stated before the results)

1. **Density and completeness.** Counts of all oMEGACat stars with F814W < X (photometry file, loose PM membership)
   in circular annuli, divided by the MGE integrated over exactly the same footprint pixels. Prediction if the excess
   is real and the bright sample complete: the F814W < 18.5 ratio is ~1.3 inside ~100" and nearly independent of the
   limit between 17.5 and 19.0; Gaia DR3 stars G < 19 in the footprint are found in HST at >= 98% at all radii; the
   F814W 18-18.5 / < 18 ratio is flat with R (masses 0.73-0.78 Msun, so segregation between them is small).
2. **Why (a), mass segregation.** For two tracers in one potential with isotropic Jeans and sigma_f = k sigma_b:
   d ln(nu_b/nu_f)/dr = -(G M/r^2)(k^2 - 1)/sigma_f^2 + d ln k^2/dr. With the measured k (all-magnitude vs bright
   HST dispersion, 1.02-1.04, doc 20), a rough estimate gives a projected bright/MGE ratio of ~1.2-1.3 at 30" relative to
   300". Prediction: the full calculation reproduces the measured ratio within its uncertainty.
3. **Why (b), not selection.** Prediction: blue and red halves of the CMD ridge, a PSF-quality-clean subset and the
   no-PM-cut sample give the same ratio; HQ kinematic selection lowers the inner ratio (HQ pass rates fall with
   crowding), which is why the tracer is fitted to all detected bright stars, not to the HQ subsample.
4. **Consistency (c), Jeans.** Spherical isotropic Jeans in the potential of a frozen Grid v3 model (ml x MGE + scaled
   sBH MGE + BH), one free scale: prediction: with the bright-star dispersion profile, the bright tracer fits better
   than the MGE tracer; with the all-magnitude profile, the order is reversed or the difference smaller. Caveat stated
   in advance: the potential was fitted with the MGE tracer and all-magnitude HST data, which favours that pairing.
5. **Model level.** The same 20 frozen Grid v3 models re-solved on the cut18.5 pack with `mge_lum` = bright MGE
   (orbit libraries reused; tracer files recomputed). Prediction: the bright tracer lowers the HST chi2 of all models,
   mostly at 10-100"; the IMBH contrast (doc 20: -31.6 with the MGE tracer) changes by less than its difference to
   prod (130), since the tracer shape inside ~10" is set by few bright stars.

## Results

Figures in \`21-figs/\` (fig21_2, fig21_3 and fig21_6 are being regenerated with the corrected panels described below;
the numbers here come from the JSON files, the split numbers from \`plot_bright_tracer.py\`).

### 1. Density, completeness and the footprint

- **Footprint.** The astrometric catalogue extends beyond the F814W photometry at R > ~250": the first run counted
  that area as covered, so the F814W-limited ratio fell to zero beyond 350" and the 200-350" normalisation was biased.
  The footprint is now built from stars with F814W (coverage 1.0 to 250", 0.72 at 250-300", 0.12 at 300-350"). This is
  also the most likely cause of the "bright drop at 300-450" (0.41)" left unexplained in doc 20.
- **Ratio to the MGE** (fig21_1a, F814W < 18.5, normalised at 200-350"): 1.40-1.52 at 4-20" (errors 0.06-0.16),
  1.28-1.33 at 20-100", 1.25 at 100-125", 1.16 at 150-175", 1.05 at 200-250", 0.94 at 250-300", 0.90 at 300-350".
  Limits 17.5, 18.0 and 19.0 agree with 18.5 within the errors outside 20" (fig21_1a).
- **Completeness** (fig21_2): Gaia DR3 stars found in HST: G < 17 0.97-1.00 at 15-350", 17 < G < 18 0.95-0.99 at
  90-350", 18 < G < 19 0.95-0.99 at 200-350" (0.83 +- 0.06 at 175-200", 36 stars). Stars with F606W < 19 that have
  F814W: >= 0.96 at every radius inside 300". Luminosity-function shape N(18-18.5)/N(< 18), normalised: 0.89-0.99 at
  20-150" (+-0.02-0.05), 0.76-0.87 at 13-25", noisy inside 10". No artificial-star tests exist in the workspace; inside
  ~90" (where Gaia DR3 has no stars) completeness rests on the limit stability and the LF shape only.
- **Gaia DR3 is not a usable reference inside ~200"**: it recovers 2-9% of the HST bright stars inside 100", 11-16% at
  100-200", 23-47% at 200-350". The MGE between 200 and ~800" is built from Gaia G < 18 counts divided by a completeness
  that is this small and steep (numdens rmin = 200", c >= 0.2).
- **JWST** (fig21_1b): JWST / MGE (normalised at 50-120") is 0.96-1.06 inside 150", 0.93 at 200", 0.84 at 260-280",
  0.70-0.80 at 300-500" (JWST azimuthal coverage there is ~10%, so PA-biased). HST / JWST (normalised at 100-150"):
  F814W < 22 1.01-1.05 at 15-150"; F814W < 19 1.03-1.10 at 15-60".

### 2. Why (a, b): most of the excess is common to all magnitudes

| F814W group | <17 | 17.5-18 | 18-18.5 | 19-20 | 20-21 | 21-22 | 22-23 |
|---|---|---|---|---|---|---|---|
| ratio to MGE at 30-100" (norm. 200-350") | 1.27-1.40 | 1.28-1.43 | 1.24-1.28 | 1.17-1.22 | 1.15-1.18 | 1.10-1.16 | 0.83-0.90 |

All groups except 22-23 (HST incomplete there) fall to 0.86-0.98 at 300-350" (fig21_3b). Relative to all F814W < 18.5
stars, normalised at 100-150" (where every quantity has full coverage):

| subset / all bright | 0-10" | 10-30" | 30-100" |
|---|---|---|---|
| F814W 21-22 | 0.89 +- 0.05 | 0.92 +- 0.02 | 0.986 +- 0.007 |
| F814W 20-21 | 0.90 +- 0.06 | 0.94 +- 0.02 | 0.986 +- 0.007 |
| F814W 19-20 | 0.97 +- 0.06 | 0.96 +- 0.02 | 0.974 +- 0.008 |
| blue half of the CMD ridge | 1.01 +- 0.08 | 0.99 +- 0.03 | 1.012 +- 0.010 |
| red half | 1.09 +- 0.09 | 1.12 +- 0.04 | 1.090 +- 0.011 |
| QFIT/o clean (worst ~20-30% removed) | 1.01 +- 0.07 | 0.96 +- 0.03 | 1.034 +- 0.009 |

- **The bright-vs-faint difference is small**: 1.5-3% at 30-100" and 4-8% at 10-30" relative to 100-150" (fig21_3a).
- **Mass-segregation prediction** (fig21_4): isotropic two-tracer Jeans with the measured k = sigma_all/sigma_bright =
  1.025 (mean of 20-300"; 1.00-1.03 per annulus) gives a projected bright/MGE ratio of 1.12 at the centre, 1.11 at 36",
  1.08 at 96", 1.01 at 251" (normalised 200-350"); k = 1.04 gives 1.21/1.18/1.14. Between 36" and 96" the prediction is
  +2.5%, of the size measured against 19-22 stars (+1.5-3%). The prediction does not reach the 1.3 against the MGE:
  segregation accounts for about a third of the log-excess against the MGE, and the measured bright-vs-faint term is of
  the predicted size. (Prediction 2 partly confirmed: right size for the bright/faint term, not for the MGE excess.)
- **Selection** (prediction 3): the clean subset agrees with all stars to 3-4%; the no-PM-cut sample is identical to
  < 1%. Colour is not neutral: the red half of the ridge is 9-12% more concentrated than the blue half inside 100". This
  can be multiple populations or crowding blends (blends move stars redder); it is not separated here. Since the
  kinematic sample contains both halves, the tracer must too. The HQ fraction of bright stars varies between 0.63 and
  0.84 with radius, with a dip at 125-175": this is why the tracer is fitted to all detected stars.
- **2D shape** (fig21_6): at 110-225" bright stars have b/a 0.90, 0.88, 0.75, 0.82, 0.79 (+-0.04 to 0.015) against the
  MGE's 0.90, 0.88, 0.84, 0.87, 0.84 over the same pixels; 19-21 stars 0.92, 0.86, 0.84, 0.85, 0.82. Both magnitude
  groups are flatter than the MGE at 160-225" by 0.03-0.09 (2-4 sigma): another MGE-construction offset common to all
  magnitudes. PA offsets are within +-5 deg (errors 2-10 deg). Inside ~60" the m = 2 estimator is uninformative.

### 3. Jeans consistency (c): prediction not confirmed

Spherical isotropic Jeans in the potential of the best no-IMBH model (027_009), one free scale (fig21_5):

| tracer | bright kinematics (11 annuli) | all-magnitude kinematics (12 annuli) |
|---|---|---|
| MGE | chi2 482, scale 0.976 | 1360, 1.011 |
| bright MGE | 938, 1.015 | 2658, 1.051 |

The IMBH model (022_002) gives 467/928 and 1314/2624. The bright tracer is worse with both dispersion profiles. Both
fits are poor in absolute terms (isotropy, no rotation, potential tuned with the MGE tracer), so this is evidence
against swapping only the tracer in a fixed potential, not against the bright tracer as such.

### 4. DYNAMITE decoupling: verified

\`make_bright_config.py\`, both models: \`parameters_pot.in\` byte-identical; \`parameters_lum.in\` equals the bright MGE;
enclosed potential mass identical (max relative difference 0); intrinsic grids finite. Cumulative 3D tracer mass
bright/base (radial shells): 1.81 inside ~1", 1.34 at ~50", 1.30 at ~130", 1.20 at ~250", 1.10 at ~350", 1.01 at ~700". Aperture masses (normalised)
bright/base, median (min-max): MUSE 1.10 (0.89-1.28), HST 1.06 (0.87-1.31), Gaia 0.95 (0.89-0.96), RVS 0.95.
Bright MGE (F814W < 18.5): 8 Gaussians, HST annulus chi2 43.7 for 22 annuli; pulls < 2 inside 200", +2.5 / -4.0 / -2.8
at 200-350" where the HST counts fall below the outer constraint (bright = current MGE beyond 300"). F814W < 18.0 /
19.0: chi2 28.2 / 41.6.

### 5. Model level: 20 frozen Grid v3 models, cut18.5 pack

| tracer | Delta kin (IMBH - no-IMBH) | HST | Gaia | MUSE | RVS | HST <10 | 10-30 | 30-100 | 100-300 | >300 | best IMBH / no-IMBH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MGE (doc 20) | -31.6 | -2.8 | -15.7 | -12.6 | -0.6 | -0.7 | +3.2 | +4.0 | -8.7 | -0.6 | 022_002 / 027_009 |
| bright MGE | **+21.0** | +8.6 | +5.6 | +5.5 | +1.4 | -2.5 | -0.2 | -3.8 | +14.8 | +0.3 | 027_005 / 026_008 |

- Every model is worse with the bright tracer: total kinchi2 +70 to +227 (HST +190 to +301, Gaia -2 to -8, MUSE -74 to
  -116). MUSE (bright, central) prefers the bright tracer; HST strongly prefers the MGE tracer in these potentials.
- The IMBH contrast moves by +52.6, mostly in the HST 100-300" shell (+23.5) and in Gaia and MUSE (+21, +18). The best
  pair changes. 100-300" is where the two tracers differ most in shape (1.25 -> 0.9) and where the MGE is least secure.
- Prediction 5 failed: the bright tracer does not lower the HST chi2, and the contrast change (+53) is not small. The
  potentials (ml, sBH mass and scale) were tuned with the MGE tracer; with orbits and potential frozen the solver must
  reproduce the HST kinematics with a tracer that is ~30% more concentrated, which the Jeans test (3) shows those
  potentials do not support. A tracer comparison needs re-fitted potentials.

## Interpretation and next step

The tracer question has two parts with different answers:
1. **MGE construction at 150-350" (dominant, ~25%).** The excess is the same for all magnitudes and is a mismatch
   between HST star counts (complete to >= 95% where testable) and an MGE built from JWST inside 150" and
   completeness-corrected Gaia DR3/DR4 counts (completeness 0.1-0.5 there) beyond 200". If the HST counts are right, the
   MGE is too extended at 150-350" for every population, i.e. for the potential as well as the tracer.
2. **Mass segregation (real, a few per cent).** Bright stars are 1.5-8% more concentrated than F814W 19-22 stars
   between 10" and 150", consistent with the measured partial equipartition.

Swapping in a bright MGE fitted to HST counts mixes both, keeps the old potential and fails in the frozen-model test.
The principled next step, in order (not launched):

**Step A: refit the number-density MGE with HST counts at 20-280" for both mge_pot and mge_lum.** Add the HST F814W < 20
annulus counts on the F814W footprint (this file's machinery; complete per section 1, and HST < 22 follows JWST within
4% inside 150") as a radial dataset in \`numdens/mge/scripts/run_final.py\`, replacing JWST beyond 100" and the Gaia
sector points inside 280"; keep Gaia beyond 300" with the level tied in the 200-280" overlap; refit the shape with the
HST b/a at 110-225" from section 2. Cost: the numdens refit is CPU-minutes to an hour on one node core set (24 starts;
not timed here) plus ~1 day of work and a user decision (the MGE is a frozen Paper 1 product). Verification: HST counts
within errors at 20-280", Gaia unchanged beyond 300", L(< R) change reported.

**Step B: tracer = refit MGE x segregation ratio S(R).** mge_lum = MGE_A x S(R) with S from the measured bright/(19-22)
ratio or from the Jeans prediction with k = 1.025 (1.00-1.12, smooth), refitted as an MGE with the same q set;
mge_pot = MGE_A. This carries only the population difference, through the already-verified \`mge_lum\` route.

**Test.** A changes the potential, so the 20 models need new orbit libraries: 20 x ~6.5 core-h (Grid v3 cost) = ~130
core-h, ~2 h on 64 cores; re-solves with tracer A and tracer B on those libraries are ~150 s each (3 x 16 threads, ~75
GB, ~30 min for both). Because ml and the sBH parameters were tuned with the old MGE, the 20 parameter sets are only a
first look; the decision needs the Grid v5 run (a few hundred models) on MGE_A with tracer B as the bright-pack
variant. Before A, a cheaper check of whether the 150-350" mismatch is in the MGE: compare the HST bright counts with
the DR4 (not DR3) member density at 200-350", where DR4's crowded-field gain is largest (numdens diag: DR4/VB21 ratio
3-100 inside 200"); this needs only the members parquet and a reader with pyarrow (absent from ENV_mkl).

## Follow-up tests D1-D3 (user: "do all the tests", 2026-12-21), predictions written before the results

**D1, cheap: HST bright counts vs Gaia DR4 member counts** (\`gaia_dr4_check.py\`, popdyn-omegaCen venv for pyarrow).
The MGE's Gaia input at 200-800" is DR4 G < 18 members divided by \`c_s(R)\` (numdens \`gaia_dr4_completeness.npz\`,
bright curve), which is not monotonic: 1.08-1.13 at 50-180", 0.99 at 224", 0.78 at 282", 0.60 at 355-447", 0.71 at
562", ~1.0 beyond 900". A real detection completeness should rise outward.
- Prediction if the 150-350" mismatch is this curve: the direct DR4 detection fraction of HST bright stars rises
  monotonically with R; (sum P / c_s) / N_HST, normalised at 150-200", rises outward by ~1.2-1.6 at 300-450" (the
  inverse of the bright/MGE fall, 1.16 -> 0.90); and DR4-corrected / MGE on full annuli is flat (the MGE reproduces
  its input).
- Prediction if instead the HST counts at 250-350" are low (mosaic edge): raw DR4 / HST jumps at 250-350" while the
  direct detection fraction stays smooth there.

**D1 result** (\`node_out/gaia_dr4_check.json\`, job \`bt21_d1b_n11\`; DR4 G < 18 <-> HST F814W < 17.33, annuli inside
the F814W footprint):

| R (") | 100-125 | 150-175 | 175-200 | 200-225 | 225-250 | 250-275 | 275-300 | 300-325 | 325-350 |
|---|---|---|---|---|---|---|---|---|---|
| (sum P / c_s) / N_HST, norm. 150-200" | 0.95 | 0.98 | 1.02 | 1.02 | 1.06 | 1.10 | 1.16 | 1.20 | 1.25 |
| raw sum P / N_HST | 1.14 | 1.21 | 1.21 | 1.16 | 1.12 | 1.04 | 1.00 | 0.94 | 0.90 |
| DR4 detection fraction of HST stars | 0.87 | 0.86 | 0.85 | 0.82 | 0.81 | 0.79 | 0.78 | 0.77 | 0.76 |

**Verdict (2026-12-21, after the source audit): c_s over-corrects, because the counts it is applied to leave out real
stars.** D1 and the numdens Gaia input both drop the DR4 sources with `astrometry_origin == gaia_source_environment`
(SEA; no P). Evidence (`d1_match_audit.py`, `d1_sea_audit.py`, JSONs in `node_out/`):
- HST F814W < 17.33 stars found in DR4 (0.2", |dG| < 0.75): 0.92, 0.95, 0.965, 0.97, 0.975, 0.97 at 50-350" with SEA,
  against 0.86 -> 0.77 without. Radius 0.1-0.3" gives the same, and median pair offsets are 1-2 mas, so the matching is
  sound. This removes both inconsistencies of the first table (wrong trend with radius and with magnitude).
- SEA sources are 16-19% of the G < 18 stars at 250-550" (29% at G < 17, 274"). DR4 is thus ~97% complete at 350" and
  the numdens curve assigns 0.60-0.67 there. Even relative to counts without SEA, the loss is ~0.8, not 0.6.
- Unique counts (SEA included, twins removed, no completeness correction) over the current MGE, normalised 700-1200":
  1.22, 1.28, 1.25, 1.10, 0.92, 0.84, 0.73, 0.74, 0.75, 0.80, 0.95 at 71-794" for G < 18; at 324-794" G < 17 and G < 19
  agree with this within 0.04. The current MGE is therefore ~25% too high at 350-600", relative to 700-1200".

Review of the audit scripts (points that could change the result):
- Mean P for SEA: safe. With P = 0.95-0.98 at R < 550" and 17-19% SEA, even P = 1 for all SEA changes the counts by
  <= 1%; at 1000" by ~1.5%.
- Twin removal (15% of SEA have a twin): dropping or doubling it moves the counts by a few per cent at most.
- **Open:** unique DR4 / HST at the same limit is not flat and exceeds 1: 1.04, 1.12, 1.20, 1.17, 1.11, 1.04 (G < 18) and
  0.95 -> 1.13 (G < 19) at 50-350", although ~97% of HST is matched. The peak moves outward with the limit (122" at
  G < 17.5, 173" at 18, 274" at 18.5, >= 324" at 19), as does the changeover from crowded-field to standard sources. So
  duplicates between origins or a G offset between them are possible; the audit tested only HST -> DR4. The effect is
  ~10-15%, smaller than the 25-35% error of c_s, but it enters the junction. `dr4_unique_counts.py` tests both.
- The SEA exclusion is marked "user decision" in numdens (`mge/scripts/dr4_gaia_inputs.py`). numdens is not changed;
  **the user should decide whether SEA sources enter the Paper 1 MGE.**
- NaN positions (the invalid-cast warnings at lines 63-64) are now excluded explicitly; the rerun
  (`bt21_refit_n11`) gives the same G < 18 and G < 19 ratios to the printed three decimals.
- Independent of D1: the F814W < 22 counts, dominated by fainter stars, also differ from the MGE in shape (HST / MGE
  1.13 inside 100", 0.91 at 250-300", 0.87 at 300-350", normalised 150-250"). That is the reason for D2; its cause is open.

**D2 design (revised after the audit; does not use the D1 match)** (`refit_mge.py`): NNLS refit of the same candidate
Gaussians (current sigma/q set + 6) to JWST inside 20" (scaled to HST at 20-60"), HST F814W < 22 counts at 20-300"
(Poisson + 1%), DR4 G < 18 member counts / c_s at 350-1500" with the numdens c_s unchanged (3%), and the current MGE
beyond 1500" (5%). The Gaia level is tied to HST at 200-300", so an error in c_s there still enters through the
junction. `--kcorr d1` also divides by the D1-based k(R) and is kept as a bracket only. Total luminosity equals the
current MGE's; the shape (q per Gaussian) is not refitted. Segregation tracer: the F814W < 18.5 counts inside 350" with
the refit's shape beyond 300" (mge_lum only). Population caveat as for the current MGE: inner (JWST / HST < 22) is
faint-inclusive, outer (Gaia G < 18) is bright.

**D2 first run (superseded: it used the D1 k(R); job `bt21_refit_n11`)**: chi2/N = 10.9/13 HST, 20.5/10 JWST, 4.3/7 Gaia;
segregation tracer 28.6/22. Enclosed 3D mass refit / current at equal total luminosity: 1.11 at 1-5", 1.15 at 20", 1.24
at 100", 1.21 at 200", 1.13 at 300", 1.02 at 500", 0.99 at 1000". The JWST part (R < 20") is the worst fit. The revised
run has not been made.

**D2 result (revised, `bt21_refit2_n11`, numdens c_s unchanged):** chi2/N = 12.4/13 HST (max pull 1.6), 20.5/10
JWST (max 2.2), 11.3/7 Gaia (max 1.8), 0.7/8 outer; HST data / refit 0.95-1.01 at 20-350"; total luminosity equal to
the current MGE's. The flattest Gaussian (q = 0.766, sigma 192") is kept, so the viewing angles are unchanged.
Enclosed 3D mass refit / current: 1.10 at 1-5", 1.14 at 20", 1.21-1.23 at 50-100", 1.19 at 200", 1.10 at 300", 1.0
beyond 500". Segregation tracer: 47.8/22, max pull 4.3, a worse fit than the refit itself. The `--kcorr d1` bracket
gives the same inner shape (mass ratio within 0.03; Gaia 4.3/7). Criterion 2 is met; JWST at chi2/N = 2.0 is on the
edge. The per-model ml factor is 0.978-0.984 for all 20 models: rescaling ml cannot absorb the change, and the
isotropic-Jeans dispersion profile still differs from the current one (residual chi2 ~20 against ~53 at ml fixed, in
units of the F814W < 18.5 errors). The refit potential is a genuinely different shape, not a renormalisation.

**D2 variant with SEA sources (run 2026-12-21, `bt21_refitsea_n11`; result below)** (`dr4_unique_counts.py`, `refit_mge.py --gaia sea`): the Gaia rows at
350-1500" become the unique DR4 counts including SEA, divided by the HST-matched completeness (constant beyond 350", its
250-350" mean). All limits G < 17, 17.5, 18, 18.5, 19 are refitted; the selected one has the smallest error-weighted
scatter against HST F814W < 22 in the same footprint at 200-350", the junction of the fit (rule fixed before the run).
The spread over limits and over the tie radius (150-250", 250-350") is the systematic. The c_s variant above is kept for
comparison.
- Prediction: the MGE drops at 350-600", so at fixed total luminosity the inner mass ratio exceeds the c_s variant's
  1.23, and the ml factor falls below 0.98.
- It fails if chi2/N of the Gaia rows is > ~2, if the limits disagree by > ~5% in M(< 100")/M_total, or if the reverse
  match shows > ~5% unmatched DR4 stars at 200-350".

- **Result (read 2026-12-22).** Selected limit G < 19 (scatter 0.009): chi2/N = 11.2/13 HST, 20.5/10 JWST, 2.2/7 Gaia, 0.3/8 outer. Enclosed 3D
  mass refit / current: 1.15 at 1-10", 1.25 at 50", 1.26 at 100", 1.23 at 200", 1.17 at 300", 1.03 at 500", 0.98 at 1000". Per-model
  ml factor 0.981-0.984.
- Against the predictions: inner ratio above 1.23, met; ml factor below 0.98, not met for G < 19 (0.95-0.98 for the brighter limits).
- Against the failure rules: Gaia chi2/N < 2, passes; reverse match 0.98-1.00, passes; the limits give 1.26-1.33 at 100", a
  spread of 5.3% against the ~5% allowed, so it is on the edge.
- Meaning: the density used in all of Grid v3 may hold about a quarter too little stellar mass inside 100". No orbit model has been run with it.

**D3 change before any D3 result:** with ml frozen, 11-24% more mass inside 200" would make every model too hot whatever
the tracer, and criterion 3 would fail for a trivial reason. Each model's ml is therefore multiplied by one factor that
keeps its isotropic-Jeans dispersion profile closest to the current one (`ml_rescale` in `refit_results.json`, with the
residual chi2 before and after). m-bh, sBH and shape parameters stay as in Grid v3. The factor is an isotropic,
spherical estimate, not a fit to the data, so a moderate loss in (a) can still come from ml.

**D3 prediction for the potential shape (written before D3):** at fixed total luminosity the refit puts 11-24% more
stellar mass inside 100" (3D, v1). That central stellar mass can stand in for part of an IMBH or a concentrated sBH
component, so the refit potential by itself should move the IMBH contrast towards no-IMBH (Delta less negative than
-31.6), whatever the tracer. The per-model ml factor rescales the whole MGE, so it cannot remove this shape change. A
contrast shift in (a) toward no-IMBH is therefore expected and is not on its own evidence about the tracer. The tracer
effect is (b) - (a) on the same libraries.

**D3 design** (\`d3_setup.py\`, \`d3_driver.py\`, \`d3_post.py\`): the 20 Grid v3 parameter sets with mge_pot = mge_lum =
refit, cut18.5 pack, in 4 output trees of 5 models (one job of 44 cores each; production stack, new orbit libraries).
Then (a) decomposition of those solves and (b) weight-only re-solves on the same libraries with mge_lum = segregation
tracer. The tree `d3/` uses the c_s refit, which D1 now disfavours; its results do not decide adoption. The SEA refit goes
to a separate tree, `d3_sea/`.

**What would favour adopting the refit for Grid v5** (written before any result):
1. D1 shows the 150-350" mismatch is in the MGE's Gaia completeness correction, not in the HST counts. (Met for
   c_s; the size of the correction is open at the 10-15% level, see above.)
2. The refit reproduces the HST counts at 20-280" (chi2/N <~ 2) and the corrected Gaia counts beyond 300", with the
   total luminosity within a few per cent of the current MGE.
3. On the 20 parameter sets with refit libraries, (a) is not worse than the current MGE in total kinchi2 for most
   models (difference <~ 20, or better), with the HST 100-300" shell improving and MUSE/Gaia not degrading by more
   than ~10 each.
4. (a) and (b) give IMBH contrasts within ~20 chi2 of each other, i.e. the remaining tracer detail (segregation) no
   longer moves the contrast by ~50. If it still does, the tracer is an open systematic and Paper 1 carries both rows.

## Not checked

- No artificial-star tests: completeness inside ~90" rests on magnitude-limit stability and the LF shape.
- Whether the HST counts at 250-350" are depressed by the mosaic edge (coverage 0.72 and 0.12); they are excluded from
  the proposed refit range for that reason.
- The red/blue concentration difference (multiple populations vs blends).
- Jeans tests are isotropic and spherical, in potentials tuned with the MGE tracer.
- The JWST filter of the "mag < 22" cut and its completeness correction (collaborator).
- Re-solves keep potentials and orbit libraries frozen; no re-optimisation of ml or the dark components.
