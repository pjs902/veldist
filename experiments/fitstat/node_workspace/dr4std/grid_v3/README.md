# Grid v3 (`dr4std/grid_v3/`) — Locked Production Stack

Production configuration, strict pre-launch gate, 3-wave GP-weighted Sobol active-infill driver (`252 models = 21 batches of 12`), and `pocoMC` GP-marginalised posterior/evidence runner for omega Cen Paper 1 Grid v3.

## Locked Production Stack (2026-12-17)
- **Engine:** `$W/dynamite-prod` (`pjs902/dynamite feature/production` >= `e17a5cf`, fused AVX-512 `libfast_orblib.so`, `libmf_nnls.so` with native `mf_set_pm_rebin` 2D PM velocity regridding, `libqp_gram.so`, `legacy_settings.directory: default`) + `$W/dynamite_analysis-prod` (`14d36ef`, Option-B escape fix).
- **Environment (`run_grid_v3.sh`):** `DYNAMITE_PM_FLOAT32=1` (0 ULP diff, saves `~1.7 TB`), `MKL_ENABLE_INSTRUCTIONS=AVX512_E4`, `MKL_THREADING_LAYER=GNU`, `GOMP_SPINCOUNT=0`, `OMP_WAIT_POLICY=PASSIVE`, unpinned threads (`unset OMP_PROC_BIND OMP_PLACES KMP_AFFINITY`).
- **Integrator / 3D Mass / Weight Solver:** `orblib_settings.integrator: dprkn8`, `intrinsic_mass_mode: shell_plus_outer_polar` (`fix1b`), `nnls_solver: mf_wseqp` (`mf_wseqp_tol: 1e-10`, `mf_wseqp_precision: mixed`), quadratic KL `ridge_mode: pearson_kl_mrad` (`ridge_kl_lambda` from Wave 3).
- **Data Pack:** `$W/dr4std/pack_v2_gg_floor/` (4 datasets: HST PM elliptical DR4 add-back, Gaia DR4 PM, MUSE, Gaia DR4 RVS; **NO LVM**; unified `prior="gg_core"` + `multinomial_floor=True`; `PSF = 0`, all weights `1.0`, no DM).
- **Priors:** `log10 M_BH [2.0, 5.0]`, `log10 mscale-sbh [-0.3, 1.0]`, `log10 rscale-sbh [-0.3, 0.5]`, `ml [2.1, 3.4]`, `q [0.2, 0.75]`, `p [0.9, 0.999]`, `u [0.95, 0.9999]`; 7-D (`alpha_seg = 0`) unless `optb_ab` passes its pre-registered adoption rule (`--seg-decision keep_8d` adds `alpha_seg in [0, 1.5]`).
- **`reuse_orblib_across_ml: false` (HARD-LOCKED):** Every model integrates a fresh orbit library (`sf = 1.0`), avoiding `cdf_regrid_matrix` spline negative cell masses (`14–400` negative cells/aperture) and linear smearing (`Δv²/6`), which far exceed `σ_mc ≈ 28` (`docs/ml-reuse-investigation.md`). Enforced unconditionally by `check_grid_v3_gate.py`, which also verifies the `e17a5cf+` `mf_set_pm_rebin` commit floor.

## 252-Model 3-Wave Schedule & `pocoMC` Inference
1. **Wave 1 (`N = 0 -> 120`, 10×12):** Global space-filling feasible Sobol across the widened prior box.
2. **Wave 2 (`N = 120 -> 180`, 5×12) & Wave 3 (`N = 180 -> 240`, 5×12):** Batched GP-weighted Sobol active infill ($a(\theta) = p_{\rm GP}(\theta)\,\sigma_{\rm GP}(\theta)$ with Kriging-Believer Schur downdates) targeting the $3\sigma$ credible region.
3. **Verify & Replica Batch (`N = 240 -> 252`, 1×12):** 6 pre-registered blind IID verification draws + 6 `ml`-perturbed replicas.
4. **Posterior & Evidence (`run_grid_v3_pocomc.py`):** Vectorized `pocoMC` on the converged fixed-noise GP surrogate (`logZ ± logZ_err`) + 64 joint GP posterior function draws checking GP interpolation error `< 5–10%` of posterior width.

## Footprint & Wall Time (252 models, `6.4–6.8 core-h / model`, `PM_f32`)
- **64 cores:** `~25–27 h` (~1.1 d) wall, `~75 GiB` peak RSS (`3 × 24.5 GiB`), `~1.1 TB` compressed disk (`>= 2.0 TiB` free headroom enforced by gate).
- **96 cores:** `~17–19 h` wall, `~75–100 GiB` peak RSS, `~1.1 TB` disk.

## Finalising & Launching (main session only)
```bash
# 1. Regenerate final config once Wave 3 (lambda_rec) & optb_ab finish:
ENV_mkl/bin/python $W/dr4std/grid_v3/stage_grid_v3.py \
  --kl-lambda <LAMBDA_REC> --seg-decision <drop_7d|keep_8d> --total-cores 64

# 2. Verify gate passes (must print GATE-PASS):
ENV_mkl/bin/python $W/dr4std/grid_v3/check_grid_v3_gate.py

# 3. Launch Grid v3 (after astronodes precheck):
$W/launch.sh grid_v3_n12 "bash $W/dr4std/grid_v3/run_grid_v3.sh --sigma-mc <SIGMA_MC>"

# 4. Run pocoMC posterior & evidence (kin-only and soft-escape):
$W/launch.sh grid_v3_pocomc_n12 "PYTHONPATH=$W/dynamite-prod:$W/dynamite_analysis-prod:$W/pocomc_pkgs:$W/dr4std/grid_v3 \
  ENV_mkl/bin/python -u $W/dr4std/grid_v3/run_grid_v3_pocomc.py --config $W/dr4std/grid_v3/config_draft.yaml \
  --sigma-mc <SIGMA_MC> --kappa <KAPPA> --out-dir $W/dr4std/grid_v3/pocomc_kin"
```
