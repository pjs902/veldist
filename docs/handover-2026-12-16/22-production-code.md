# 22 — Production code consolidation (`feature/production`, escape term, small fixes, A7 mirror)

Date: 2026-12-17. Owner: Track-2 agent.

## Verdicts

1. **Production DYNAMITE (`pjs902/dynamite`, branch `feature/production`, commit `9da0f3d` merging `feature/perf-scan` @ `9fd961e` + `feature/nnls-hillclimb` @ `de63767` onto `5728c59` / `cd92a19` / `0de7c1c`): READY.**
   - Unknown `weight_solver_settings` keys raise `ValueError` (`dynamite/config_reader.py:54-65`).
   - All Grid v3 regulariser and solver keys (`ridge_mode: pearson_kl_mrad`, `ridge_kl_lambda`, `ridge_kl_prior`, `ridge_kl_prior_floor`, `admm_rho`, `admm_polish_gap`) are read and tested (`dev_tests/test_ridge_kl.py`, `dev_tests/test_admm_polish.py`).
   - `MassSegregationMGE` `alpha = 0` produces byte-identical `parameters_pot.in` with and without an sBH (`dev_tests/test_v2_option_b_ml.py`), and all `infil/` files are verified byte-identical via the fixed `seg_byte_check.py`.
   - `ProperMotions` datasets hard-code `PSF = {'sigma': [0.0], 'weight': [1.0]}` (`dynamite/data.py:103-104`).
   - Optional `fix1b` intrinsic-mass mode (`intrinsic_mass_mode: shell_plus_outer_polar` + `intrinsic_core_r_arcsec`, `intrinsic_shell_rel_err`, `intrinsic_polar_floor_rel`, `intrinsic_small_shell_thresh`, `intrinsic_small_shell_rel_err`) ported cleanly from `feature/grid-v2-fixes` (`7997ed5` intrinsic-mass subset + `e704537`), **excluding** `uniform_w`/`ridge_mu` and `dataset_weights`. Default (`legacy`, key absent) is byte-identical to production rows (`dev_tests/test_intrinsic_mass_mode.py`).
   - `_AdmmPolish` hardened (`5728c59`) against weak-KL rank-deficient bulk adds (Cauchy-interlacing halving in `_next_support`) and boundary-orbit flickering (unconditional `periodic = 250` trigger, `max_attempts = 60`, `max_rounds = 60`); verified locally (`34 passed`, `ruff`/`ty`/`vulture` clean) and on `astro-node-12` (`test_polish_n12`: **52/52 passed** in 61.5 s, `exit 0`, `libfast_orblib.so OK`).
   - **Performance consolidation (`9da0f3d`, staged & verified in `$W/dynamite-prod-v2` on `astro-node-13`):** cleanly merged `origin/feature/perf-scan` (`9fd961e`: C++20/AVX-512 fused SIMT8 `DPRKN8-FREE76`, OpenMP `interpolgrid`, `Makefile` auto-`icpx 2026.1`, self-describing `DYNAMITE_PM_FLOAT32=1`) and `origin/feature/nnls-hillclimb` (`de63767`: C++20/OpenMP/MKL `mf_wseqp` + `wseqp`, Round-0 `_AdmmPolish._initial_pd_support`), plus cross-branch fix (`9da0f3d`) so `_mf_nnls.cpp` reads self-describing float32 PM records (`nb == cnt * 4`). Verified on `astro-node-13`: **`build_dynprod_v2_n13`** (**95 passed, 10 skipped**, `012_tub_E05 fused=True cpu=2.63s wall=5.72s`) + **`verify_dynprod_v2_step7_n13`** (real `.bz2` 45k-orbit E2E: `exit 0`, `certified=True`, `gap=1.51e-18`, `nnz=3251`, `symd=0`, `max_dw=9.38e-10`, `dchi2_kin=+1.28e-4`, `solve_s=81.15s`, `peak_rss=24.58 GiB`). Ready for atomic swap `$W/dynamite-prod-v2 -> $W/dynamite-prod` once `ab_hst_emp_n11` finishes.
2. **Escape term completeness & occupancy log x-axis (`pjs902/dynamite_analysis`, branch `feature/production`, commit `14d36ef` off `feature/elliptical-maps` `70d6c36`): READY.**
   - `escape.py`, `escape_chi2.py`, and `escape_feasibility.py` now inspect every component in `cmp_list` exhaustively (not only `DarkComponent`), include `MassSegregationMGE` at `ml * alpha` (`alpha = 0` identical to absent; `alpha > 0` matches the analytic potential), expose `EscapeFeasibility.psi_torch`, and raise `NotImplementedError` on any unknown component type instead of silently ignoring it.
   - Root cause of linear x-axis on orbit occupancy plots diagnosed and fixed: `_shell_r_edges` truncates the final shell edge at `rmax_arcsec < 10**logrmax`, making `_is_log_spaced` return `False` for every omega Cen plot (`rmax_arcsec = 1800` vs `5012`). Fixed in `dynamite_analysis/diagnostics.py` by recording `log_r` on occupancy dicts and recognising clipped-tail log edges in `_is_log_spaced`.
   - Inspected `/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite_analysis` (read-only): all 10 modified files in its dirty working tree were already ported into `feature/elliptical-maps`. Cloned `feature/production` into `$W/dynamite_analysis-prod` for veldist-fitstat use.
3. **Small fixes: READY.**
   - `posterior_kappa.py`: multi-scale `extra_boxes` around `z0` (`h` and `0.2*h`, exact closed-form `q(u)`), dual-score `stratified_cap` keeping both lowest `mu - 2*sd` and lowest `mu` plus nearest candidates to basin training points (`must_keep`) with exact Horvitz–Thompson weights, explicit `min_iter` recorded in JSON/report, replicas retained (`test_posterior_kappa.py`: 13/13 passed). Synced to `$W/dr4std/inference/`.
   - Option-B full `infil/` check script (`$W/tmp/dyn_v3/seg_byte_check.py`): fixed missing `ol.LegacyWeightSolver` attribute on `__new__`-constructed `LegacyOrbitLibrary`; rerun queued in `build_dynprod_n12`.
   - `*.dens.npz` caches in `$W/dr4std/grid/NGC5139_output/models/*/datfil/`: 114 files across 57 model directories, **204.19 GiB** (`219,249,476,280` bytes), `missing_bz2 = 0`. Nothing reads them except `dynamite/orblib.py`'s optional speed cache. Deletion handed to coordinator (5 non-legacy dirs include models read by active Track-1 jobs; safe to delete once those finish).
4. **A7 mirror: COMPLETE.** 148 node scripts/configs/small JSONs (< 1 MB) mirrored into `experiments/fitstat/node_workspace/` (plus updated `posterior_kappa.py`, `test_posterior_kappa.py`, `seg_byte_check.py`, `jobs-prep/build_dynamite_prod.sh`). One cited temporary script (`audit_turbo/pmwalk_scan_tmp.py`, doc 13) no longer exists on the node.
5. **Node build (`$W/dynamite-prod` + `$W/dynamite-prod-v2` + `$W/dynamite_analysis-prod`):** Original `$W/dynamite-prod` (`5728c59`) left untouched while live `mfloor_*`/`ab_hst_emp_n11` jobs run. Consolidated `9da0f3d` built and verified in `$W/dynamite-prod-v2` on `astro-node-13` (`build_dynprod_v2_n13` + `verify_dynprod_v2_step7_n13`): all 7 Fortran/`icpx 2026.1` binaries + `libfast_orblib.so` + `libmf_nnls.so` + `libqp_gram.so` (zero `libiomp5`); **95 passed, 10 skipped** (21 modules); `012_tub_E05 fused=True 2.63 s`; 45k-orbit `.bz2` `mf_wseqp` E2E `exit 0` (`gap = 1.51e-18`, `symd = 0`, `solve_s = 81.15 s`, `24.58 GiB` RSS). `$W/dynamite_analysis-prod` (`14d36ef`) verified **76/76 passed**.

---

## 1. Production DYNAMITE (`pjs902/dynamite` `feature/production` @ `9da0f3d`)

- Base: `feature/production-v3-kl` (`0de7c1c`, linear on `feature/turbo-round` -> `feature/turbo-fixes` -> `feature/production-v3`).
- Verified existing guarantees:
  - `dynamite/config_reader.py:27-65`: `KNOWN_WEIGHT_SOLVER_SETTINGS` + `_check_weight_solver_keys` raises `ValueError` on unknown keys (including `uniform_w`, `ridge_mu`, `ridge_mu_cap`, `dataset_weights`).
  - `dynamite/weight_solvers.py:922-964, 1958-1965`: `_ridge_kl_settings`, `_mrad_orbit_prior`, `NNLS._ridge_kl_diag`, `admm_rho`, `admm_polish_gap`.
  - `dynamite/data.py:103-104`: `if self.proper_motions: self.PSF = {'sigma':[0.0], 'weight':[1.0]}`.
  - `dev_tests/test_v2_option_b_ml.py`: `MassSegregationMGE` `alpha = 0` byte-identity (with and without `StellarBlackHolesMGE`).
- **Ported `fix1b` intrinsic-mass mode (`cd92a19`):**
  - Files: `dynamite/config_reader.py`, `dynamite/weight_solvers.py`, `dev_tests/test_intrinsic_mass_mode.py`, `dev_tests/test_lint_ours.py`.
  - New config keys registered in `KNOWN_WEIGHT_SOLVER_SETTINGS`: `intrinsic_mass_mode`, `intrinsic_core_r_arcsec`, `intrinsic_shell_rel_err`, `intrinsic_polar_floor_rel`, `intrinsic_small_shell_thresh`, `intrinsic_small_shell_rel_err`.
  - `_intrinsic_mass_settings()` validates mode (`'legacy'` default or `'shell_plus_outer_polar'`; rejects e.g. `'TODO_audit_reg'`) and parameter bounds.
  - Wired into `get_observed_mass_constraints`, `construct_nnls_matrix_and_rhs`, `construct_adelie_matrix_and_rhs`, `construct_gram_and_rhs_blockwise`, and `solve()` metadata (records `intrinsic_mass_mode` in `orbit_weights.ecsv` meta only when non-legacy).
  - **1-shell `k0` discrepancy noted between `ab_gram_study.py` and `mges.py`/`7997ed5`:**
    - `NNLS._intrinsic_shell_edges_arcsec` uses the exact Fortran/MGE radial shell boundaries from `dynamite/mges.py:1057-1062`: `edges[i] = 10**(logrmin + (logrmax - logrmin + log10(0.5)) * i / quad_nr)`. At omega Cen's `(logrmin=-0.5, logrmax=3.7, quad_nr=40, core=15")`, `edges[17] = 14.357"` and `edges[18] = 17.970"`, giving **`k0 = 17`**.
    - `dr4std/ab_proto/ab_gram_study.py:369-374` approximated the edges with `np.geomspace(10**logrmin, 10**logrmax, n_r)` (omitting the `log10(0.5)` shift), giving **`k0 = 16`** (`sh_r_hi[15] = 13.043"`, `sh_r_hi[16] = 16.714"`). Thus `audit_reg` includes 1 extra polar shell (`11.47"–14.36"`) relative to `7997ed5`.
    - For the same `k0`, `dev_tests/test_intrinsic_mass_mode.py::test_shell_plus_outer_polar_matches_ab_gram_study_m_ctrl` proves `NNLS`'s mass rows and Gram `(G, v)` match `ab_gram_study._add_mass_rows_to_gram` at `M_CTRL` (`shell=0.004, polar=0.020, lum=0.010, sb=0.020, core=15"`) to `rtol=1e-13`.
- **Hardened `_AdmmPolish` for weak-KL & collinear supports (`5728c59`):**
  - Root cause found by Track 1's real-library KL audit (`audit_reg_fast.py`): in `0de7c1c`, `_AdmmPolish._attempt` bulk-added all violating `lam < 0` orbits at once; under weak KL (`ridge_shift ~ 1e-12..1e-16`), `P_{S_new}` became numerically rank-deficient so `dpotrf` returned `info > 0` on Round 2 and aborted the attempt. In addition, a flickering boundary orbit could prevent exact 10-iteration support-freeze from triggering polish.
  - Fix in `dynamite/weight_solvers.py` (`_AdmmPolish`):
    - `_next_support()` sorts violating orbits `lam < 0` most-negative first, tries the full bulk add first (zero change on well-conditioned solves), and on `dpotrf` failure halves `k -> k//2 -> ... -> 1 -> 0` (at `k = 0`, `S[xS > 0] <= S` is a principal submatrix of a PD matrix so Cauchy interlacing guarantees it is PD).
    - `step()` adds an unconditional periodic polish check every `periodic = 250` iterations (and raises `max_attempts = 60`, `max_rounds = 60`) so a flickering boundary orbit cannot starve polish.
  - Tests in `dev_tests/test_admm_polish.py`:
    - `test_rank_deficient_collinear_weak_kl_certifies`: constructs a collinear weak-KL problem (`shift ~ 2e-16..3.6e-12`) and explicitly asserts full bulk add `S_bulk` fails `_solve_on_support` (`dpotrf` non-PD) while `_attempt(S0)` and full `AdmmNonNegSolver` certify to `<= 1e-4` and match Lawson–Hanson.
    - `test_periodic_polish_triggers_despite_flickering_orbit`: verifies `step()` triggers on the periodic cadence even when the active set changes every iteration.
  - Local verification on `5728c59`: `test_admm_polish.py`, `test_ridge_kl.py`, `test_intrinsic_mass_mode.py` (**34 passed**); `ruff check`, `ruff format --check`, `ty check`, and `vulture` all clean.
  - Pulled fast-forward into `$W/dynamite-prod` (compiled Fortran executables + `libfast_orblib.so` remain intact; pure Python change). Verified on `astro-node-12` via `$W/jobs-prep/test_dynamite_prod_polish.sh` (`$W/logs/test_polish_n12.log`, 2026-12-17 14:51–14:53 UTC): `libfast_orblib.so OK`, **52 passed** in 61.53 s (`test_admm_polish.py`, `test_admm_free_p.py`, `test_admm_mixed_precision.py`, `test_admm_relaxation.py`, `test_ridge_kl.py`, `test_intrinsic_mass_mode.py`), `exit 0`.
- **Performance consolidation (`6864a65` + `515b58a` + `9da0f3d`):**
  - Clean zero-conflict merges of `origin/feature/perf-scan` (`9fd961e`: C++20/AVX-512 fused SIMT8 `DPRKN8-FREE76` + AoSoA `ip_accel` + AVX-512 `bin_orbit` + OpenMP `ip_setup_grid` + `Makefile` auto-`icpx 2026.1` + self-describing `DYNAMITE_PM_FLOAT32=1` in `_fast_orblib.{c,py}`/`orblib.py`) and `origin/feature/nnls-hillclimb` (`de63767`: C++20/OpenMP/MKL `mf_wseqp` + `wseqp`, `scripts/build_nnls_engines.sh`, Round-0 collinear-dust fallback in `_AdmmPolish._initial_pd_support`).
  - Cross-branch compatibility commit (`9da0f3d`): updated `dynamite/_mf_nnls.cpp` (`load_pm_file_streaming`) to support self-describing float32 PM records (`nb == cnt * 4` from `DYNAMITE_PM_FLOAT32=1`) alongside float64 (`nb == cnt * 8`), added `test_mf_nnls_loads_float32_and_float64_pm_identically` (including an odd `3x3` block) in `dev_tests/test_pm_float32_reader.py`, and bound `settings = self.config.settings` once in `dynamite/model_iterator.py` (`0` new `ty` diagnostics).
  - Local verification on `9da0f3d`: `test_lint_ours` (`ruff check --no-cache`, `ruff format --check`, `vulture`) 3/3 passed; `ty` 0 diagnostics on all 10 new/merged CLEAN modules & 0 `OURS_FUNCS` regressions; local pytest across 19 modules with locally compiled `libmf_nnls.so` & `libqp_gram.so`: **91 passed, 16 skipped** (Linux OpenMP `libfast_orblib.so` tests verified on node).
- **Local test & lint results (`dynamite-wt-prod`):**
  - 15 light test modules (`test_intrinsic_mass_mode.py`, `test_ridge_kl.py`, `test_v2_option_b_ml.py`, `test_admm_*`, `test_orblib_io_speedups.py`, `test_orblib_failure_hygiene.py`, `test_zero_error_guard.py`, `test_array_contracts.py`, `test_gram_aperture_groups.py`, `test_combine_mirror_aperture_locality.py`, `test_fit_exclude_sets.py`, `test_hold_across_passes.py`): **81 passed, 10 skipped** (C-extension/node-only tests skipped locally, run on node).
  - `test_lint_ours.py`: `ruff check`, `ruff format --check`, and `vulture` all passed; `ty` produced **0 diagnostics** on `dev_tests/test_intrinsic_mass_mode.py` and **0 new diagnostics** above `lint/ty_baseline_ours.json` in `dynamite/weight_solvers.py`.

---

## 2. Escape Term Completeness & Occupancy Plot (`pjs902/dynamite_analysis` `feature/production` @ `14d36ef`)

- **Root cause of Option-B escape omission:** Both `escape.py:301` and `escape_feasibility.py:152` skipped any component failing `isinstance(cmp, physical_system.DarkComponent)`. Because `MassSegregationMGE` inherits from `Component` (not `DarkComponent`), it was silently skipped.
- **Principled fix (`14d36ef`):**
  - `dynamite_analysis/escape.py`:
    - Factored `_mge_terms_from_mge(model, mge)` shared by `psi_stars`, `psi_sbh_mge`, and new `psi_seg_mge(model, cmp, r_arcsec)` (`ml * alpha * psi(mge_pot)`, zeros when `alpha = 0`).
    - `psi_components(model, r_arcsec)` iterates over every component in `model.config.system.cmp_list` exhaustively: `TriaxialVisibleComponent` (via `psi_stars`), `Chi2Ext` (non-potential, skipped), `Plummer`, `StellarBlackHoles`, `StellarBlackHolesMGE`, `NFW`, `MassSegregationMGE` (omitted when `alpha = 0` so output is identical to absent; included when `alpha > 0`), and raises `NotImplementedError` on any unknown component type.
  - `dynamite_analysis/escape_chi2.py`: documented that `MassSegregationMGE`'s dimensionless `alpha` scales with `ml` (no `sf**2` rescaling needed in `_model_with_physical_masses`).
  - `dynamite_analysis/escape_feasibility.py`:
    - `setup()` iterates exhaustively over `cmp_list`, handles `MassSegregationMGE` via `_fit_seg` (constant when shape-invariant within `max_rel_err`, else polynomial in `(q, p, u)`), and raises `NotImplementedError` on any unknown component type.
    - Factored `psi_torch(phys)` (sums `const`, `stars`, `seg`, `plummer`, `sbh`) so `log_p_torch(phys)` calls `_log_p_torch_from_vesc(sqrt(2 * psi_torch(phys)))`.
    - Note on `active_gp_inference_v2.py::_TidalEscapeWrapper`: its `log_p_torch` rebuilds `psi` from `b._const, b._stars_poly, b._plummer, b._sbh` plus its own `_seg_psi_ml1`, so it does **not** double-count `MassSegregationMGE` when paired with updated `EscapeFeasibility`.
- **Occupancy plot log x-axis (`dynamite_analysis/diagnostics.py`):**
  - `_shell_r_edges` truncates the final bin edge at `rmax_arcsec`, leaving a shorter final log-step whenever `rmax_arcsec < 10**logrmax`. `_is_log_spaced` required all log-steps equal and returned `False`, leaving every real omega Cen occupancy plot on a linear x-axis.
  - Fixed `_is_log_spaced` to accept a clipped final log-step, recorded `log_r` on the dicts returned by `orbit_rlz_occupancy` and `orbit_corner_occupancy`, and passed `log_x=occ.get('log_r')` to `_edges_image` across `plot_orbit_rlz_occupancy`, `plot_orbit_rlz_occupancy_panels`, and `plot_corner_occupancy`.
- **Node `dynamite_analysis` audit:**
  - Node jobs (`$W/jobs/*.sh`) previously set `PYTHONPATH=...:/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite_analysis` (read-only, belongs to another project; HEAD `a5bb4b5` with 10 modified files: `escape.py`, `escape_feasibility.py`, `global_maps.py`, `profiles.py`, `relative.py`, `report.py`, and 4 test files).
  - Inspected `git diff` of all modified source files: `log_p_bound`, `imbh_offset`, `_log_p_torch_from_vesc`, `global_maps.footprint`, `profiles.gammainc`, `relative._CACHE_VERSION = 'v2'`, and `report._mask_infeasible` are all already present in `feature/elliptical-maps` (`70d6c36`).
  - Cloned `pjs902/dynamite_analysis` `feature/production` (`14d36ef`) into `$W/dynamite_analysis-prod`. Grid v3 and veldist-fitstat jobs should point `PYTHONPATH` to `$W/dynamite-prod:$W/dynamite_analysis-prod`.
- **Local tests (`dynamite_analysis-wt-prod`, conda `main` env with `torch` + `dynamite-wt-prod`):**
  - `tests/test_escape.py`, `tests/test_escape_chi2.py`, `tests/test_diagnostics.py`: **76/76 passed** (including new tests for `MassSegregationMGE` `alpha = 0` identity, `alpha > 0` analytic far-field & `v_esc`, `EscapeFeasibility` torch surrogate, unknown-component `NotImplementedError`, and clipped-shell log-x occupancy plots).
  - Full suite: **436 passed, 2 skipped, 3 pre-existing unrelated failures** (`test_maps.py:116` and `test_surveys.py:34` expect older local laptop data-pack shapes; `test_report.py:60` imports `tests.test_diagnostics` without `.` on `PYTHONPATH`).

---

## 3. Small Fixes

### 3a. `posterior_kappa.py` (Doc 15 items 1–3)
- File: `experiments/fitstat/node_workspace/dr4std/inference/posterior_kappa.py` (and `test_posterior_kappa.py`), synced to `$W/dr4std/inference/` and `py_compile`-clean on node.
- **Item 1 (candidate construction & cap):**
  - `mixture_candidates` now supports `extra_boxes` with exact closed-form density `q(u)`. `candidates()` allocates a dedicated multi-scale share (`min(0.20, 0.5*(1-alpha_uniform))`, split half at `h` and half at `0.2*h`) around the GP-mean minimum `z0`, preventing `z0` from being diluted by `1/(n_models + 1)` in 7D.
  - `stratified_cap` now deterministically retains (inclusion probability 1, `log_incl = 0`): lowest `mu - 2*sd`, lowest `mu` (`extra_scores=(mu,)`), and nearest candidates to every basin training point (`must_keep=train_nearest`, capped to leave at least `n_max // 4` random tail slots), with exact Horvitz–Thompson weights for the remaining uniform subsample. `argmin(mu)` is also forced into `keep` before capping.
  - Verified in `test_posterior_kappa.py` (**13/13 passed**): unbiasedness (`sum(exp(log_incl)) == N`, `E_q[1/q] == 1`), `argmin(mu)` preserved even when 4,000 high-`sd` distractors beat it on `mu - 2*sd`, and at `kappa -> small` (`1e-3` in 1D, `1.0` on a 7D corner quadratic) the GP-mean posterior collapses onto `min(mu)` / `z0`.
- **Items 2–3:** `--min-iter` defaults explicitly to `6` (turbo-only; `0` = all) and is now recorded in the JSON summary (`"min_iter"`) and text report. `load_rows` keeps duplicate-parameter replicas (verified by new unit test `test_load_rows_keeps_replicas_and_filters_min_iter`).

### 3b. Option-B full `infil/` byte-identity check (`seg_byte_check.py`)
- Location: `$W/tmp/dyn_v3/seg_byte_check.py`, mirrored at `experiments/fitstat/node_workspace/tmp/dyn_v3/seg_byte_check.py`.
- Root cause of `AttributeError: 'LegacyOrbitLibrary' object has no attribute 'LegacyWeightSolver'`: the script bypassed `LegacyOrbitLibrary.__init__` via `__new__` and omitted `ol.LegacyWeightSolver` (read at `dynamite/orblib.py:1062`).
- Fix: set `ol.LegacyWeightSolver = c.settings.weight_solver_settings.get("type") == "LegacyWeightSolver"` (verified via AST scan that all 11 `self.*` attributes read by `create_fortran_input_orblib` are now populated) and default the production code dir to `$W/dynamite-prod`. Rerun queued as step 6 of `build_dynprod_n12`.

### 3c. Occupancy plot x-axis
- Covered in §2 above (`dynamite_analysis/diagnostics.py`, commit `14d36ef`).

### 3d. `*.dens.npz` cache inventory (deletion deferred to coordinator)
- Path: `$W/dr4std/grid/NGC5139_output/models/*/datfil/*_qgrid.dat.bz2.dens.npz`.
- Count: **114 files** across **57 model directories** (2 per directory: `orblib_qgrid.dat.bz2.dens.npz` and `orblibbox_qgrid.dat.bz2.dens.npz`, `1,923,241,020` bytes each).
- Total size: **204.19 GiB** (`219,249,476,280` bytes).
- Paired `.dat.bz2` check: **`missing_bz2 = 0`** (all 114 backing `.dat.bz2` archives are intact).
- Readers: `grep` across `$W/dynamite-*`, `$W/dr4std/`, `$W/audit_reg/`, `$W/audit_turbo/`, and `dynamite_analysis` confirms **nothing** reads `.dens.npz` except `dynamite/orblib.py`'s optional `_load_density_cache` fallback cache.
- Directories: the 52 legacy-era directories (`orblib_000_*` through `orblib_005_*`) plus 5 turbo-era directories (`orblib_006_007`, `orblib_007_001`, `orblib_012_002`, `orblib_013_010`, `orblib_016_010`). Coordinator notified to hold deletion of the 5 active dirs until running `audit_reg`/`rerun_kl` jobs finish.

---

## 4. A7 Mirror (`experiments/fitstat/node_workspace/`)

- Mirrored **148** node scripts, configs, and small JSONs (< 1 MB; total ~1.6 MB; zero orbit libraries, zero large outputs, zero sensitive/collaborator strings) under the same relative path as `$W`:
  - `audit_reg/`: `audit_reg.py`, `run_audit_reg.sh`, `summarise.py`, `out/{cf01,m701}_solve_meta.json` (Track-1's newer `audit_reg_fast*` / `score_saved*` left untouched for Track 1)
  - `audit_turbo/`: `fixes/`, `orbit_potential/`, `pipeline/`, `weight_solving/` (all scripts, configs, and small result JSONs/summaries)
  - `dr4std/rerun_top/`: `run_all.sh`, `run_group.sh`, `run_rerun.py`, `seed424{2,3,4,5}/config.yaml` (Track-1's `resolve_kl*` left untouched)
  - `dr4std/lowmbh/`: `check_escape.py`, `run_lowmbh.py`, `run_lowmbh.sh`, `{A,B}/config.yaml`
  - `dr4std/inference/posterior_scale_jobs/`: `kappa_prod.sh`, `posterior_scale_check.py`, `posterior_scale_laplace.py`, `replicas_basin_fix4.sh` (`replicas_basin.sh` already present locally)
  - `dr4std/diag_fix1ab/`, `dr4std/diag_v2_fixes/`: all small scripts/JSONs
  - `tmp/gp_audit/`: all audit scripts and small JSONs (`gp_loo_audit.*`, `esc_cut_audit.*`, `preregister_lowmbh.*`, `followup.*`, `z0check.py`, `escdiff.txt`, `peek*.py`)
  - `tmp/dataprep_audit/`: `s1.py`–`s10.py`
  - `tmp/dyn_v3/`: `compare_v3.py`, `run_v3_cells.sh`, `run_v3kl_cells.sh`, `seg_byte_check.py` (fixed), `test_v3_same_library.py`, and `runs/*/{config.yaml,result.json,gram_profile.json}`
  - `jobs/`: `audreg_{701,cf01}.sh`, `kappa_{one,prod5}_n13.sh`, `lowmbh_{A,B,B_n11}.sh`, `ps_replicas_n12.sh`, `rerun_top_n11.sh`, `v3_cells.sh`, `v3kl_cells.sh`
  - `jobs-prep/build_dynamite_prod.sh`, `jobs-prep/test_dynamite_prod_polish.sh`, `jobs-prep/build_dynamite_prod_v2_n13.sh`, `jobs-prep/verify_dynprod_v2_step7_n13.sh`
- Already mirrored in `veldist` prior to this pass: `dr4std/grid/`, `dr4std/ab_proto/`, `dr4std/grid_v3/`, `dr4std/inv/`, `dr4std/option_b_ml/`, `dr4std/diagnostics/`, `dr4std/inference/active_gp_inference*.py`.
- **Could not find on node:**
  - `audit_turbo/pmwalk_scan_tmp.py` (cited in doc 13 as a temporary profiling script; removed on node prior to this pass).

---

## 5. Node Checkout Build & Verification (`build_dynprod_n12`)

- Cloned `$W/dynamite-prod` (`feature/production` @ `cd92a19`, later fast-forward pulled to `5728c59`) and `$W/dynamite_analysis-prod` (`feature/production` @ `14d36ef`).
- Prepared `$W/jobs-prep/build_dynamite_prod.sh` (mirrored in `veldist`):
  1. `make clean && make nogal triaxmass triaxmassbin sbh_probe` in `$W/dynamite-prod/legacy_fortran`
  2. `gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Wextra _fast_orblib.c -o libfast_orblib.so -lm` in `$W/dynamite-prod/dynamite`
  3. Light `dynamite-prod` `dev_tests` (18 modules incl. `test_fast_orblib_bounds.py`, `test_psf_rng_chunk_invariance.py`, `test_sbh_fortran.py`)
  4. `dynamite_analysis-prod` `tests/test_escape.py`, `tests/test_escape_chi2.py`, `tests/test_diagnostics.py`
  5. `test_posterior_kappa.py`
  6. Fixed `seg_byte_check.py` comparing `$W/tmp/dyn_v3/base` vs `$W/dynamite-prod` (with and without `MassSegregationMGE` at `alpha = 0`).
- **Execution results (`$W/logs/build_dynprod_n12.log`, `astro-node-12`, 2026-12-17 13:16–13:30 UTC):**
  1. Fortran build: **PASS** (`orbitstart`, `orbitstart_bar`, `orblib_new_mirror`, `orblib_bar`, `triaxmass`, `triaxmassbin`, `sbh_probe` compiled cleanly).
  2. C/OpenMP extension: **PASS** (`libfast_orblib.so` 57 KB, `dynamite._fast_orblib.available() == True`).
  3. `dynamite-prod` light dev tests (18 modules incl. C-extension & Fortran): **81 passed, 10 skipped** (79.5 s).
  4. `dynamite_analysis-prod` (`test_escape.py`, `test_escape_chi2.py`, `test_diagnostics.py`): **76 passed** (95.2 s).
  5. `test_posterior_kappa.py`: **13 passed** (5.6 s).
  6. `seg_byte_check.py`: ran all 3 configs (`base`, `prod_noseg`, `prod_seg0`) to completion with zero `AttributeError` (all 5 `infil/` files written: `orblib.in`, `orblibbox.in`, `orbstart.in`, `parameters_lum.in`, `parameters_pot.in`):
     - `prod_noseg == base`: **True** on all 5/5 files.
     - `prod_seg0 == base`: **True** on `orbstart.in`, `parameters_lum.in`, `parameters_pot.in`; `diff -u` on `orblib.in` and `orblibbox.in` showed **1 line only**: `-1.0 1.0 [kins psf 3]` vs `+1.0 0.0 [kins psf 3]` (LVM PSF 1.0 in `dr4std/grid/input/` vs 0.0 in `dr4std/grid_v3/input/`, an artifact of `seg_byte_check.py` pointing only `seg_cfg` at `grid_v3/input/`). Updated `seg_byte_check.py` to set `grid_v3/input/` on both `base_cfg` and `seg_cfg`.
- **Follow-up `_AdmmPolish` hardening test (`$W/logs/test_polish_n12.log`, `astro-node-12`, 2026-12-17 14:51–14:53 UTC):**
  - After fast-forward pulling `5728c59` into `$W/dynamite-prod` (no Fortran/C rebuild required), `$W/jobs-prep/test_dynamite_prod_polish.sh` verified `orblib_new_mirror` + `libfast_orblib.so OK` and passed all 6 ADMM/KL/intrinsic-mass test modules (**52 passed** in 61.53 s, `exit 0`).
- **Consolidated `feature/production` (`9da0f3d`) build & E2E verification (`$W/dynamite-prod-v2`, `astro-node-13`, 2026-12-17 19:24–19:53 UTC):**
  - Staged into `$W/dynamite-prod-v2` (leaving `$W/dynamite-prod` untouched while live `mfloor_*` / `ab_hst_emp_n11` jobs finish; ready for atomic swap once `ab_hst_emp_n11` exits).
  - **`build_dynprod_v2_n13` (`$W/logs/build_dynprod_v2_n13.log`):**
    1. `legacy_fortran` (`make nogal triaxmass triaxmassbin sbh_probe`): **PASS** (auto-detected Intel `icpx 2026.1`, `ldd orblib_new_mirror` confirmed `libimf.so` + `libsvml.so` linked + OpenMP `gfortran`).
    2. `dynamite/libfast_orblib.so` (57 KB) + `dynamite/libmf_nnls.so` + `dynamite/libqp_gram.so` (`g++` + MKL GNU, zero `libiomp5` dep): **PASS** (`ALL NATIVE ENGINES OK`).
    3. 21-module `pytest` on `ENV_mkl`: **95 passed, 10 skipped, 0 failed** (316.6 s).
    4. Smoke check A (`012_tub_E05`, `DYNAMITE_INTEGRATOR=dprkn8`, `DYNAMITE_PM_FLOAT32=1`): **PASS** (`fused=True`, `cpu=2.63 s`, `wall=5.72 s`, `pm_f32_bytes=395,753`, `libfast_orblib.so walk_pm_records_file OK: nnz_vals=7222`).
    5. (Step 7 in `build_dynprod_v2_n13` hit deleted scratch dir `$W/nnls_hillclimb/libs/012_002_plain`; re-run cleanly against the real `.bz2` library below.)
  - **`verify_dynprod_v2_step7_n13` (`$W/logs/verify_dynprod_v2_step7_n13.log`, `exit 0`):**
    - Real compressed `.bz2` 45,000-orbit `orblib_012_002/ml02.91/` (`KL lambda=10`, `fix1b`) through `dynamite.config_reader.Configuration` -> `NNLS/mf_wseqp` (`mixed`) at 16 threads:
    - **`certified=True`**, **`polish_gap = 1.51e-18`**, **`nnz = 3,251`**, **`supp_symdiff = 0`**, **`max_abs_dw = 9.38e-10`**, **`chi2_kin = 522,887.8200`** (`dchi2_kin = +1.28e-4`), **`solve_s = 81.15 s`** (`G=61.55 s`, `C=6.97 s`, `Sp=9.87 s`, 429 GF/s), **`peak_rss = 24.58 GiB`**.
    - Diagnostic on `load_s = 193.30 s`: `lbzip2`/`pbzip2` are not installed on `astro-node-13`, so `_mf_nnls._resolve_dat_files` ran single-threaded `bunzip2` (2 workers) on the 6 `.bz2` archives (~1.25 GB compressed -> ~14 GB uncompressed), accounting for ~160 s of `load_s`; confirms plain `.dat` under `defer_orblib_compress: true` in Grid v3 keeps `load_s ~ 30 s` (`~110 s` total E2E).

---

## What Was Not Checked

- Did not run heavy full-library orbit integrations or `posterior_kappa.py` end-to-end on the real 184+24 model grid (deferred until Grid v3 / Track-1 verdicts).
- Did not re-run `dynamite` `test_start_grid.py` locally (requires `agama`, not installed in laptop `.venv`).
- Did not delete any `*.dens.npz` files (coordinator action after active Track-1 jobs finish).
- Did not modify `active_gp_inference_v2.py` or `grid_v3/config_draft.yaml` (owned by Track 4 / coordinator).
