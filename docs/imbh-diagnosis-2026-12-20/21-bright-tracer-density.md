# 21. A tracer density for the bright kinematic sample (2026-12-21)

Code: `experiments/fitstat/imbh_diag/bright_tracer/` (= `$W/dr4std/imbh_diag/bright_tracer/`):
`measure_bright_density.py` (density, completeness, shape, kinematics, Jeans, bright MGE), `plot_bright_tracer.py`,
`make_bright_config.py` (DYNAMITE decoupling + verification), `resolve_bright.py` + `compare_bright.py` (20 frozen
Grid v3 models), driver `run_bright_tracer.sh measure|prep|resolve|compare`. Figures: `21-figs/`.

**Status: design and verification scripts written; node results pending (job `bt21_measure`).** The provenance and
DYNAMITE-design sections below are established from code and files; every number marked "pending" comes from the
node job and is filled in when it returns.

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
mass and per-aperture masses change as intended. Result: pending.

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

Pending (node jobs below).

## Not checked (so far)

- No artificial-star tests exist in the node workspace or the oMEGACat files used here; completeness of bright stars
  is checked against Gaia DR3 and internally, not injected.
- The bright MGE takes its shape (q per Gaussian) from the current MGE; test 3 of the measure job checks the bright
  b/a against the MGE's over the same pixels, but no separate shape fit is made.
- Beyond 300" the bright MGE follows the current MGE (Gaia G < 18 to 800", G < 20 beyond): the 0.73-0.78 vs
  0.77-0.79 Msun difference there is ignored.
