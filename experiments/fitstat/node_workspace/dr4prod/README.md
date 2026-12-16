# dr4prod: DR4 Gaia in the production omega Cen DYNAMITE setup (gold-standard single model)

Prepared 2026-12-03, NOT launched. Launch: see "Launch" below.

## Input pack: input/NGC5139_perstar_dr4_xeast/
Copy of prod/input/NGC5139_perstar_xeast/ (cp -p; original untouched) with ONLY these three files replaced by the DR4
sharpened per-star pack (x-East frame), renamed gaia_dr4_veldist_* -> gaia_veldist_*:

| file | md5 | was (DR3) md5 |
|---|---|---|
| gaia_veldist_aperture.dat | 2d5f78b6e1ea6ef063fd6a4caf4b1414 | 3ba36dce420cd623d876980b1feb954d |
| gaia_veldist_bins.dat | b92c781e01790f32e3dd3d1d61e6cb53 | 60e41537bf1a253abc46db456e7590dc |
| gaia_veldist_pm_2dhist.npz | 2eea25426f5339913c8d53d05c7eee5f | 6c96cdf4813d8d1843e67a2514738479 |

Source (local laptop, copied by scp): veldist/experiments/fitstat/work/dr4rows_in300/sharp/xeast/gaia_dr4_veldist_{aperture.dat,bins.dat,pm_2dhist.npz},
built by veldist/experiments/fitstat/export_stars_gaia_dr4.py from omegaCen/dynamite_dataprep/NGC5139_input/gaia_dr4_in300_veldist
(relative_pm/dr4_inner300.py: DR4, stars r >= 300 arcsec, 69 bins, 30035 stars, 27x27 cells, vxrange 55.72 km/s), then
dynamite_frame.convert_datapack -> xeast. All other files are byte-identical to prod/ (md5 diff checked).
gaia_veldist_pm_2dhist_v4hist.npz in the copy is an unused DR3 leftover from prod (the config does not read it).

## Config / job
- config.yaml: gprun/config_stage3.yaml with io dirs, 8 parameters fixed at the gprun best model (orblib_007_005/ml02.93,
  kinchi2 13696.9: m-bh 1e4, mscale-sbh 0.9291992117067485, rscale-sbh 0.842084784681153, q 0.6373021471500396,
  p 0.9966549038887024, u 0.9997036831915379, ml 2.9257507920265198), LegacyGridSearch, n_max_mods 1, n_max_iter 1,
  total_cores 48, ncpus 1, orblib_chunks 24 (24 x 2 families = 48 processes), ncpus_weights 1.
- run_one.py: single-model driver (gp_run.py cannot start an empty table and asserts a /gp output dir).
- ../jobs/dr4prod_gold.sh -> ../logs/dr4prod_gold.log and ../logs/dr4prod_gold.exit.
- PYTHONPATH is dynamite-6aa90a7 (what gprun used), not dynamite-fitstat: only 6aa90a7 has pm_laplace_rowspace_kappa /
  pm_laplace_working_set.
