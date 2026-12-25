# 26-03 Fresh audit: the orbit libraries

Scope: a5_library.py, potfile.py, enclosed.py, bright_truth.py, run_a5.sh, a5_lib ... a5_lib40, and the two refitted density files.
Scripts and raw output (node): `/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/audit26/03-libraries/check_{libs,mge,seg}.py` and `.out`. "Ran" = I computed it; "reasoned" = I did not.

## 1. Verdict

The libraries hold the models the docs say they hold: I rebuilt every one of them from the files the integrator reads and found no wrong mass, unit, M/L, distance, tracer or grid. Dark masses inside 20" are quoted correctly, but every *stellar* mass from `potfile.inside` is 16-25% too low.
The weak point is the design, not the bookkeeping: with the new density every 3e4 model also has at least 4.0e4 Msun of dark mass inside 20", so "3e4 excluded" is partly "too much mass inside 20" excluded", and "2e4 close to excluded" holds only for F814W < 19.5; at F814W < 18.5 the same log gives "allowed" by the registered limits.

## 2. Findings, worst first

### F1. "2e4 is close to excluded" depends on the magnitude cut, and the other cut is not reported (weakens a conclusion)
- *Attacked:* doc 25, R2-9 result (a); doc 23 line 15 ("2e4 is close to excluded (+14 to +16) and 1e4 undecided").
- *Evidence (read from `$N/logs/r2_9_read1.log`):* the registered recipe (lowest D over the shapes, minus the lowest D without a black hole, models at M/L 2.3 and 40" at 2.4, second floor), prior centre 0 / -0.075:

| M_BH | F814W < 19.5 (in the doc) | F814W < 18.5 (in the log, not in the R2-9 text) |
|---|---|---|
| 1e4 | +6.1 / +4.0, undecided | +2.5 / +1.5, **allowed** |
| 2e4 | +15.9 / +14.1, undecided, near excluded | +4.8 / +3.9, **allowed** |
| 3e4 | +32.5 / +29.8, excluded | +19.1 / +17.9, excluded, by 2-3 |

- For 2e4 at < 18.5 the best shape is the 40" core. It is better than the same core without a black hole (9.0 against 10.7).
- *Why it matters:* F814W < 18.5 is the Paper 1 baseline, and the tracer in these libraries (`mge_refit_seg_sea`) was built from the F814W < 18.5 counts. The 18.5-19.5 stars are scored with a tracer that is not theirs, and with the fitted extra speed (eta -0.10 to -0.15 in the black hole models).
- *Fair to the authors:* the 19.5 cut was registered before the run, < 18.5 has half the stars (2536 against 5363) so a smaller D is expected, and R2-6 did show both cuts.
- *Confidence:* high for the numbers; medium that the cut, not only the star number, matters.
- *Smallest fix:* print both cuts in R2-9 and doc 23; say "2e4 allowed at < 18.5, undecided at < 19.5".

### F2. The new-density black hole libraries do not separate M_BH from the mass inside 20" (weakens a conclusion)
- *Attacked:* a5_library.py, A5B 32, 33, 37, 38 (remnants lowered only to keep the mass inside 100"); doc 25 R2-9 "3e4 excluded", "no black hole of 2e4 or more hides behind the choice of core".
- *Evidence (ran, exact integration):* black hole + remnants inside 20", and D (< 19.5, centre 0, second floor, counted from the CMC shape without a black hole):

| model | 0 | 1e4 | 2e4 | 3e4 |
|---|---|---|---|---|
| CMC shape, 2.3 | 2.72e4: 0 | 3.49e4: 8.8 | 4.27e4: 25.0 | 5.05e4: 38.8 |
| 1.5 times wider, 2.3 | 2.73e4: 3.9 | 3.49e4: 6.1 | 4.28e4: 26.7 | - |
| 40" core, 2.4 | 1.36e4: 9.6 | - | 3.12e4: 15.9 | 4.01e4: 32.5 |

- Along the CMC shape M_BH and the 20" mass rise together, so either could cause D. The "wider" profile has the *same* 20" mass as the CMC shape at every M_BH, so it does not test this either.
- Interpolating the CMC row at equal 20" mass (rough, reasoned): the 40" core with 2e4 is ~11 worse, with 3e4 ~13 worse. So of the +32.5 for 3e4 about 13 belongs to the point mass itself and about 19 to too much mass inside 20". 13 is below the kill limit of 16.
- The one new-density model with a black hole and the preferred 20" mass (a5_lib33:8, 2e4, 2.67e4 inside 20") has one M/L and only 8.0e4 inside 100"; the doc itself says its M/L is off (all data +490).
- *Counter-evidence:* with the old density, 2.7e4 in the 92" core (2.93e4 total inside 20") had D 17.1 / 15.4 at one M/L (doc 25, R1-3 table). So 3e4 may well stay excluded. It is not shown for the new density.
- The project's own rule (doc 24, B14) is "quote the mass inside 20" and not M_BH".
- *Confidence:* high on the masses, medium on the split of D.
- *Decisive test (proposal, 6 models, first start grid):* new density, 92" Plummer, black hole 2e4 and 3e4, remnant mass `(1.24e5 - M_BH) / CORED_100` units, M/L 2.3 / 2.4 / 2.5. This puts about 2.3e4 and 3.3e4 inside 20". *Excluded* if D >= 16 for both prior centres and both cuts at the best M/L; *not excluded* if <= 5. Until then write: "3e4 is excluded for remnants with 1.2e5 Msun inside 100" in the shapes tested".

### F3. `potfile.inside` is 16-25% too low for the stars, at every radius (cosmetic for the dark mass, matters for any stellar or total mass)
- *Attacked:* potfile.py, `inside`, comment "needs the flattened integral if stars matter beyond ~50"". The limit in this comment is wrong: the error is there at the centre too.
- *Evidence (ran):* I deprojected each Gaussian with the formulas of triaxpotent.f90 (recovers the table p and q to 1.5e-5) and integrated the triaxial Gaussians over a sphere. potfile / exact:

| | dark, 20" | stars, 20" | stars, 100" |
|---|---|---|---|
| old density | 0.9998-0.9999 | 0.837-0.845 | 0.80 |
| new density | 0.9999 | 0.792 | 0.754 |

- *Cause:* the mass 2 pi I sigma^2 q is right in total, but a flattened Gaussian (q down to 0.45 in 3D) is denser at the centre than a sphere of the same mass.
- *Effect:* total mass inside 20" is 270-450 Msun too low, 1-3% of 1.5-3e4: no verdict changes. Stars inside 100" are 2.5e4 to 4e4 too low, as large as the black hole under test.
- The refit's gain in stellar mass inside 100" is **+31%**, not the +26% of doc 21 (spherical), at equal total luminosity: +21.5% at 20" (doc: 1.15 at 1-10"), +25% at 200". At the M/L actually used (2.3 against 2.447) it is 1.55e5 against 1.26e5 Msun, +2.9e4.
- *Fix:* the exact function is ~15 lines (`enc` in check_libs.py), or correct the comment and never quote stars or totals from it. *Confidence:* high.

### F4. The extra 11" Gaussian of the bright tracer is not required by the counts (weakens the use of this tracer in the centre)
- *Attacked:* `mge_refit_seg_sea.ecsv`, first row (I = 759, sigma 11").
- *Evidence (ran; counts rebuilt from the stored ratios and pulls, R < 100", 15 annuli):* refitting with and without it gives chi2 11.2 and 11.5. It changes chi2 by 0.3.
- It makes the 3D tracer density 1.64 times the mass density at 1" and 1.50 at 10", but only 1.13 and 1.11 in projection. Without it the central 3D density is ~20% lower (reasoned from the amplitudes) at the same quality of fit.
- Inside 4" there are ~55 bright stars, 0.79 +- 0.14 of what the tracer predicts: no sign of the central excess.
- R2-8 said the counts behind this Gaussian must be checked "if (a) passes". (a) was killed, so the check was not made, but the libraries of R2-9 rely on this tracer.
- *Effect:* unknown in D; not measured. *Confidence:* high that the data do not need it, low on the size of the effect.
- *Test:* tracer refitted without 11" on the potentials of a5_lib35:1, a5_lib38:1 and a5_lib33:1 (mge_lum only). *Harmless* if every D difference moves by <= 2; *a problem* if >= 5.

### F5. The build check never looks at the tracer or the start grid (cosmetic today, a trap)
- *Attacked:* a5_library.py `check_same_potential`: with REFIT it compares only `REFIT[0]` (mge_pot). `parameters_lum.in` is read by no check, and for the M_CORED, B16 and M_LINE libraries the nE / nI2 / nI3 lines are not checked either. R2-8 rests entirely on the tracer swap.
- *Evidence:* I checked all of them (section 3): all right. *Fix:* two asserts.

### F6. Small text errors (cosmetic)
- "Mass inside 20"" is the total in the R1-3 and R2-2 tables (2.9e4, 1.5e4) and the dark mass only in R2-8 (2.7e4, 1.4e4), for the same models. Say which.
- "Equal mass inside 100"" does not mean equal mass further out: in the CMC shape with 3e4 the dark mass inside 300" is 2.1e4 lower, in the wider profile 4.2e4 higher. The "all data" column therefore mixes this in.
- The CMC template was made at 5.43 kpc and used at 5.494 with the same surface density: its mass is 2.4% higher (reasoned from the file header). No effect on the null model, whose scale is fitted.

## 3. Attacked and not broken (all ran)

- **All 122 models of a5_lib to a5_lib40**: rows.json = all_models.ecsv = parameters_pot.in for M_BH, M/L, softening and remnant scale; M/L folder name agrees; every model has its own orbit library (no reuse across M/L).
- **M/L on the right part:** DYNAMITE divides the remnants by M/L before writing and Fortran multiplies all Gaussians by it. The remnant mass is the same at every M/L (3.05e5 Msun for the null at 2.2 to 2.55).
- **Remnant size:** scaling the radius keeps the mass (surface density / rscale^2).
- **Plummer cores:** the MGE equals the analytic Plummer sphere to 0.15% from 2" to 300".
- **Equal mass inside 100":** 1.20e5 (40" core), 1.24e5 (CMC and wider, all M_BH), 1.24e5 (60" core), 1.44e5 (1.8e5 core): equal within each family to better than 0.4%. The 60" core with black holes (a5_lib20) also has equal *total* mass inside 300" (1.293 to 1.297e6), as claimed.
- **Distance** 5.494 kpc, viewing angles and the remaining settings are the same in the pot and lum files.
- **Grids:** begin.dat has nE x nI2 x nI3 times 3 in each index for the four libraries I opened (24, 29, 33, 40). Orbit numbers 14,960 / 15,000 / 15,180 / 15,624 and 30,360 / 30,912 / 31,680 agree with the docs. a5_lib39 and 40 use the grid and seed of a5_lib27.
- **Tracer files:** a5_lib33-35, 38-40 = new/new, 36 = new potential with old tracer, 37 = old potential with new tracer; amplitudes compared line by line. The copies in the input folders have the same md5 as the originals.
- **Refitted density files:** no negative Gaussian (smallest 0.56), no cusp (3D density falls by 7% from 1" to 10" in the potential), total luminosity equal to the old one, flattest q kept. Projected change +18-19% inside 50", -8% at 300", -18% at 500".
- **Shape:** the refit is flatter than the old MGE (axis ratio 0.851 against 0.876 at 200", 0.813 against 0.847 at 300") although flattening was never fitted. The change goes towards the measured one (doc 21: 0.75-0.82 at 160-225").
- **M/L of the black hole models in R2-9** is not bracketed from above. With the curvature of the null scan I get a best M/L of ~2.32 for 2e4 (reasoned): this does not rescue it.

## 4. Simplifications

1. Replace the `A5B` numbers, `GRID`, `MODELS`, `FLAT`, `REFIT` and the four check branches by one YAML list (name, M_BH, remnant template / mass / size, M/L, pot, lum, grid, seed). *Check:* regenerate config.yaml and rows.json for all trees and compare with the existing ones; must be identical apart from paths.
2. One build check for all: read the pot and lum files, compare with the request (M_BH, M/L, both density files, remnant mass and sigma, grid lines). ~15 lines instead of ~50. *Check:* passes on all existing libraries; my check_libs.py already does most of it.
3. run_a5.sh: the chain of `[ "$A5B" = n ] && T=...` is the rule `a5_lib$((A5B+1))` for A5B >= 1; keep that one line. *Check:* same T for A5B = empty, 1 ... 39.
4. enclosed.py: `PC` duplicates `Pot.pc`; `mass`, `cored`, `pick` belong to finished tests (B11, B14-B16) and can go once their logs are archived. Keep `profile`. *Check:* bright_truth.py, a5_library.py, real_scan.py and density_read.py use only `R` and `profile`.
5. mge.ecsv holds 5 Gaussians with I < 0.002 that are written as 0.00 into parameters_pot.in: they do nothing. Drop them when the density is next changed. *Check:* the enclosed mass is unchanged to 1e-5.

## 5. Not checked

- Orbit integration, weights, certificates and D itself: I took D from the logs.
- What the random seed changes in the start grid.
- That the HST counts behind the refit are right (completeness, footprint, the Gaia junction). Limits on G give 1.26-1.33 for the 100" ratio (doc 21), not repeated.
- Counts for F4 were rebuilt from stored ratios and pulls, not from the catalogue.
- The relaxation times in enclosed.py, and whether 2.7e4 of remnants against ~2e3 of stars inside 20" is physically plausible.
- The truth of R1-9 beyond its parameters (black hole 3.86e4, M/L 2.522 are right); I did not check its tracer file.
