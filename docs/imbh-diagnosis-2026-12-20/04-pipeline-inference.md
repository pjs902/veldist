# 04 — Pipeline/inference machinery: can it see a 4.5e4 M☉ IMBH? (2026-12-20)

Hypothesis family: the modelling/inference machinery (orbit library, weight solver, χ²→likelihood, GP/pocoMC) cannot see a central mass even when one is present.
Scope: Grid v3 (`$W/dr4std/grid_v3`, pack `$W/dr4std/pack_v2_gg_floor`), read-only. Nothing was launched or edited on the nodes. Small read-only python ran on astro-node-12 (scripts copied to `/tmp/pesmith_c*.py` there) and on the laptop (`all_models.ecsv` copied to the session scratchpad).
VERIFIED = read from a file or computed by me from files; INFERRED = my reasoning or order-of-magnitude estimate.

## Verdict

**Mostly ruled out as the primary cause; one real weakness (parametrisation coupling, plus a geometry-roughness/under-optimisation risk) is "possible" and must be tested.**

- The machinery does see central mass: adding 4.5e4 M☉ on top of a fixed sBH raises the r < 30″ HST χ² from 96 to 298 and the total χ² by +1,402 (VERIFIED, iter-17 ladder below). It is not blind.
- The bulk data **actively disfavour** a 4.5e4 IMBH in Grid v3, by +124 to +168 χ² (bin minima), ≈ 180–245 in −2 ln L at κ = 0.69. They are not merely uninformative. The pocoMC kinematics-only posterior is M_BH = 158 / 238 / 446 M☉ (q16/50/84), piled against the 100 M☉ prior floor (VERIFIED).
- That penalty does **not** come from the centre. At 45k with the sBH mass cut to conserve central mass (mscale 5.88 → 1.76), the r < 30″ HST χ² is 105 against 96 for the best low-M model, i.e. +9. The penalty sits at 30–300″: HST +365 and +344, against Gaia −0 and MUSE −40 (VERIFIED, same ladder).
- So the IMBH loses because, in this sBH parametrisation (one CMC-5e3 MGE shape scaled by mscale and rscale), removing central dark mass to make room for a point mass also removes ~2e5 M☉ of extended dark mass at 30–300″ that the bulk fit wants (INFERRED from the ladder). This is a parametrisation coupling, not an inference failure. It overlaps with the sBH-degeneracy family.

## (a) Orbit library central resolution — ruled out

- Config (VERIFIED, `grid_v3/config_draft.yaml`):
  - library: nE 30, nI2 25, nI3 20, dithering 3; logrmin −0.5 (0.32″), logrmax 3.7; 200 orbital periods, 50,000 samples, dprkn8 integrator, actions initial conditions;
  - BH: Plummer softening a = 0.01;
  - intrinsic grid: quad_nr 40.
- Energy shells are log-spaced by 0.145 dex, so **12 of 30 shells (40% of orbits) have characteristic radius < 13″** (arithmetic from the config; doc 07 C already flags ~47% inside 18″ as wasteful). The library over-resolves the centre rather than under-resolving it.
- I did not count pericentres from the orbit files (a full library read, about 25 GB, so not "light"). The shell count makes it unnecessary.

**Data side (VERIFIED, pack npz).** The limiting resolution is the data, not the orbits:
- HST: 5″ pixels; only 5 Voronoi bins with centroid r < 13″ (2,107 of 610,821 stars) and 2 bins inside 10″ (974 stars). PM grid is 23×23 cells of 7.2 km/s (±82.8 km/s).
- MUSE: no aperture inside 10″ (first shell 10–30″: 4 apertures, 672 stars).
- The sphere of influence (~13″) is therefore sampled by about 2.6 HST pixels and about 2k stars. *Whether 2k stars is the right count for the HST catalogue inside 13″ is a data-prep question for another agent.*

## (b) Weight-solver regularisation — possible but small; untested at the production λ

- Grid v3 uses `ridge_mode: pearson_kl_mrad` with prior `mass_radmass` (floor 1e-5), **λ = 0.5**, mass rows `shell_plus_outer_polar` (fix1b), solver `mf_wseqp`. The prior does not depend on M_BH (doc 11: md5-identical across M_BH).
- The old production ridge's anti-IMBH bias (−5,480 → −4,300 under KL; fix1b removed most of it) is not in Grid v3.
- The λ-plateau test (doc 21: λ = 1/10/100 gives Δχ²_IMBH −156.9 / −153.4 / −127.9) was done on the **old pack** at λ = 10 and fixed geometry (cf01 vs m701). It has **not** been repeated on `pack_v2_gg_floor` at λ = 0.5, where the whole χ² is ~50× smaller (11k vs 550k), so the relative weight of the penalty is different. Status: UNVERIFIED for Grid v3. Cheap to fix (test T2).

## (c) χ² → likelihood scale and σ_mc — ruled out as "swamped by noise/temperature"

- pocoMC uses ln L = −½ Δχ²_GP / κ with **κ = 0.69** and **σ_mc = 2.08** (VERIFIED, `pocomc_336_*/pocomc_summary.json`, `sigma_mc_v2/sigma_mc_summary.json`: 3 seeds at G1_012_002, span 3.9). The old T = 2000 problem is gone.
- At κ = 0.69 a 2σ preference needs only Δχ² ≈ 2.8. The observed anti-IMBH Δχ² of +124 to +168 is about 60× that. Detection is not hidden under noise or temperature: the sign is wrong.
- **Caveat 1 (VERIFIED numbers, INFERRED meaning): geometry roughness ≫ σ_mc.** The audit twin pairs differ by only Δψ ≈ 1–1.4° (u − p ~1e-4 vs 3e-3) yet differ by Δχ² = 115–152 (`audit_diag/audit_summary.json`).
  - σ_mc = 2.08 measures seed noise only, at one point. The χ² surface is deterministically rough at the 100-χ² level in the viewing angle, the same size as the IMBH penalty.
  - The GP uses fixed noise 2.08, so it must interpolate that roughness. The pocoMC epistemic gate fails for mscale (epistemic_width_frac 0.98).
  - The bin-minimum M_BH profile can therefore be biased by under-optimised angles at high M_BH. Only 21–37 models per 0.2 dex above 10^4.4, against 85 in the lowest bin.
- **Caveat 2: κ = 0.69 comes from nll_shape against χ² spans in the basin (`kappa_empirical`), and the exact −2 ln L there is dominated by clipped stars.** Every model has 157–353 HST stars at p < 1e-30, each costing about 138 in −2 ln L.
  - Along the iter-17 ladder the clipped count falls from 279 to 157 as M_BH rises from 116 to 45k. That change alone (~16.8k) explains the monotone Δnll = −14,469 in favour of 45k, while χ² moves +1,402 against.
  - **Do not cite nll_ext/nll_shape as IMBH evidence** without an outlier mixture. The κ calibration inherits the same contamination (INFERRED).
- **Information content of the histogram statistic (VERIFIED computation, `/tmp/pesmith_c8.py`).** Using the pack's own σ per cell, a 10% central dispersion rise gives:
  - Δχ²_hist = 18 (r < 10″), 38 (r < 13″), 184 (r < 30″);
  - against the error-free per-star Fisher limit 4N(0.1)² = 39 / 84 / 406.
  - So the histogram χ² keeps ~45% of the ideal information: lossy by ×2.2, not blind. With measurement errors the true loss is smaller.
- **Expected bulk IMBH signal (INFERRED, order of magnitude).**
  - A 4.5e4 M☉ point mass in a cored tracer (r_c ~ 1 pc) raises σ by ~10% inside 10″ and ~3–4% at 10–30″. Against a *no-extra-mass* model that is Δχ² ~ 20–60 in the histogram statistic.
  - Against an sBH model with the **same enclosed mass at ~10–30″** the difference is only the point-versus-distributed profile in 2 apertures: a few % in σ, Δχ² ≲ 10. That is below the 100-χ² viewing-angle roughness.
  - The ladder confirms it: at 45k with mscale 1.76, the r < 30″ χ² is within +9 of the best low-M model.

## (d) GP / pocoMC coverage — adequate range, profile under-sampled at high M_BH

- Prior: log10 M_BH ∈ [2, 5] uniform (reasonable; 100 M☉ is just a floor). VERIFIED.
- 372 done models, M_BH up to 9.8e4; 34 above 3e4 and 28 above 4e4, with mscale, rscale, q, p, u and ml all varied (VERIFIED from `all_models.ecsv`).
- Bin-minimum profile (Δkinchi2 relative to best 10,830.1):

| log10 M_BH | 2.2–2.8 | 3.0–3.4 | 3.6–4.0 | 4.0–4.2 | 4.2–4.4 | 4.4–4.6 | 4.6–4.8 | 4.8–5.0 |
|---|---|---|---|---|---|---|---|---|
| Δχ² | 0–7 | 34–59 | 63–79 | 74 | 98 | 124 | 168 | 313 |
| n models | 71 | 26 | 47 | 38 | 37 | 21 | 16 | 12 |

- The best models at every M_BH have mscale 3.6–6.7, i.e. 1.7–3.1e5 M☉ of extended sBH mass with r50 ≈ 100–160″. ml rises from 2.44 to 2.55 at high M_BH.
- The kinematics-only pocoMC M_BH is 158 / 238 / 446. The G26 soft-escape run moves it to 11.1k / 11.9k / 12.8k (`pocomc_336_free_g26`), so the fast stars alone set the IMBH.

## (e) Earlier tests (from docs, not re-run)

- Doc 11 / doc 21 (old pack): at fixed geometry, Δχ²_IMBH(100 vs 12.3k) went from −5,480 (production ridge) to −153 (fix1b + KL). Split by dataset: HST **+2,247 for the IMBH**, Gaia −2,192 against.
- Counterfactuals cf05/cf06: sBH concentration alone moves χ² by +6.7k / +19.5k. The sBH lever dominates the M_BH lever.
- No injection-recovery with a known IMBH has ever been run for the Paper 1 pipeline.
  - `dr4std/grid_v4_exact/mocks_dev` (exact-LL detour, truth Cored 22k) and the E2 plan (`docs/e2-mock-plan.md`, never executed) are the only mock tooling.

## Decisive tests (designed; nothing launched)

Speed rules applied: solve-only on existing Grid v3 libraries wherever possible (`mf_wseqp` certified solve 93–108 s each, VERIFIED from `sigma_mc_summary.json`). New integrations only where unavoidable, using the production stack (`$W/dynamite-prod`, dprkn8, `DYNAMITE_PM_FLOAT32=1`, `DYNAMITE_QGRID_LIGHT_ONLY=1`, 6.4–6.8 core-h per model). **No orbit-library reuse across M/L**: Grid v3 hard-locks `reuse_orblib_across_ml: false` because the CDF-spline regrid creates negative cells (doc 26 §6.2, `docs/ml-reuse-investigation.md`), so it is unverified and excluded.

### T1 — Full-pipeline injection-recovery on existing libraries (the decisive one)

1. **Truth.** An existing Grid v3 library at M_BH ≈ 4.5e4 with realistic sBH: the best model in the 10^4.6–4.8 bin (mscale 3.62, rscale 1.60, Δ = +168), plus `orblib_017_010` (45k, mscale 1.76). Control truth: `orblib_016_002` (116 M☉).
2. **Capture h.** Capture the model cell masses h_a at the solved weights by adapting `mocks_dev/capture_model_h.py`. Its idiom is a proxy around the solver call (built for the exact solver). For Grid v3, use the `rescore_v4.py` / `_prepare_kinematic_block` hook from the E2 plan. About 10–20 min per truth (one library read).
3. **Draw stars.** Keep every real star's aperture, position and error covariance; draw v_true from h_a with sub-cell CDF refinement (E2 plan step 2) and add the star's own error. Template: `mocks_dev/mock_draw.py`. Minutes.
4. **Rebuild the pack with the production veldist prep** (gg_core, multinomial_floor=True, pinned K = 23 / 165.6 km/s HST grid, Gaia K = 17, MUSE pinned): `fit_all_bins_2d` / `fit_all_bins` and the writers, matching `pack_v2_gg_floor`.
   - **To write**: a headless pack builder reproducing `pack_v2_gg_floor` (the notebooks/scripts behind it are not yet wrapped).
   - Cost: about 1 h per seed on a node (HST 1,406 NUTS bins). UNVERIFIED on a node; the E2 plan estimates ~2.2 h on the laptop at n_jobs = 4.
   - **Asimov shortcut first:** pack = h_truth with the real per-cell σ. No veldist, 0 h. It separates "statistic/parametrisation" from "veldist prep".
5. **Refit.** Solve-only refits of Grid v3 libraries on the mock pack via `run_mock_refit.py` (datfil symlinked, nothing written to real model dirs).
   - Stage A: 60 basin libraries spanning M_BH 100–1e5, about 60 × ~3 min / 5 parallel ≈ **40 min**.
   - Stage B: all 372 libraries, ≈ 4 h on one node or ≈ 1 h across four. Then rerun `run_grid_v3_pocomc.py` on the mock χ² table (about 4 min).
6. **Readout.**
   - Does the profile/posterior recover 4.5e4, or reproduce the real-data pattern (low M_BH + high mscale)?
   - Per-shell Δχ² between truth and the best low-M impostor.
   - Same for the 116 M☉ control.
   - Wall clock: Asimov ≈ 1.5 h; one noisy seed ≈ 3 h; 3 seeds in parallel on 3 nodes ≈ 3 h.
   - Caveat: the truth library is in the refit set, which favours recovery slightly. Excluding it (nearest-neighbour libraries only) is the stricter variant, at the same cost.

### T2 — Regulariser λ plateau on the Grid v3 stack (solve-only)

- Re-solve the iter-17 ladder (`orblib_017_000..011` + `016_002`, 13 libraries) at λ ∈ {0.05, 0.5, 5, 50} on real data: 52 solves ≈ **1–1.5 h** on one node.
- Pass: Δχ²(45k − 116) at fixed sBH and at conserved central mass changes by less than ~10 between neighbouring λ.

### T3 — sBH/IMBH decoupling profile (needs integration)

- At the best (q, p, u), M_BH ∈ {116, 1.5e4, 4.5e4}, with the sBH given **independent inner and outer mass**. Either a two-component sBH MGE (inner < 30″ scale and outer scale; *must be written*, a new `StellarBlackHolesMGE` template), or mscale × rscale grids at 4 points per M_BH.
- 12 models, one batch, about 80 core-h ≈ **~1 h wall on 96–152 cores**. ml varied by fresh integration (2 values gives 24 models, ≈ 2 h).
- It tests whether the +124 to +168 anti-IMBH penalty is purely the coupled extended-mass cost.
- The same batch, at the best angles, also tests the geometry-under-optimisation risk in (c) caveat 1.

## Not checked

- Pericentre counts from orbit files.
- Whether 2,107 HST stars inside 13″ is the full usable central sample (data-prep family).
- A per-shell decomposition of the best 10^4.6–4.8 grid model (it is not in `grid_v3_decomp.json`; only 19 models are).
- The exact definition of κ_empirical beyond its JSON summary.
- Anything in `paper1_grid_v3/` or `grid_v4_exact` beyond listing the `mocks_dev` tooling.
