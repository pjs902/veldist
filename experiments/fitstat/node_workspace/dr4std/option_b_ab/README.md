# Option-B Mass-Segregation A/B Test (`dr4std/option_b_ab/`)

Decisive 18-model A/B test (rule A4) on the **locked production stack** to decide whether Grid v3 stays **7-D** (`alpha_seg = 0`) or expands to **8-D** (`alpha_seg in [0, 1.5]`).

## Locked Production Stack
- **Engine:** `$W/dynamite-prod` (`feature/production` >= `e17a5cf`, fused AVX-512 `libfast_orblib.so`, `libmf_nnls.so` with native `mf_set_pm_rebin` 2D PM velocity regridding, `DYNAMITE_PM_FLOAT32=1`, `MKL_ENABLE_INSTRUCTIONS=AVX512_E4`, `GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE`, unpinned threads) + `$W/dynamite_analysis-prod` (`14d36ef`, Option-B escape-term fix verified 76/76 tests).
- **Integrator / Mass / Solver:** `DPRKN8` (`orblib_settings.integrator: dprkn8`), `fix1b` (`intrinsic_mass_mode: shell_plus_outer_polar`), `mf_wseqp`, quadratic KL (`pearson_kl_mrad`, `--kl-lambda <WAVE3_LAMBDA_REC>`).
- **Data:** `$W/dr4std/pack_v2_gg_floor` (4 datasets: HST PM elliptical DR4 add-back, Gaia DR4 PM, MUSE, Gaia DR4 RVS; NO LVM; unified `gg_core` + `multinomial_floor=True`; `PSF = 0`, no dataset weights, no DM). Staged via read-only symlinks in `option_b_ab/input/` with canonical `mge_seg_limepy_d017.ecsv` (`md5=60320b8148b010767c1ee7950f0815e0`).
- **Hard-locked exact physics (`reuse_orblib_across_ml: false`):** Every model integrates its own fresh orbit library (`sf = 1.0`), avoiding `cdf_regrid_matrix` spline negative cell masses (`14–400` negative cells/aperture) and linear smearing (`Δv²/6`), which far exceed `σ_mc ≈ 28` (`docs/ml-reuse-investigation.md`). Commit floor stays `e17a5cf`.

## Matrix (18 fresh orbit-library models = 2 anchors × 3 α × 3 ml)
- `G1_012_002` (`M_BH = 16.5k`, `mscale = 1.97`, `rscale = 0.55`, `ml_0 = 2.91`)
- `G2_007_001_lowM` (`M_BH = 3.2k`, `mscale = 1.96`, `rscale = 0.72`, `ml_0 = 2.91`)
- `alpha_seg in {0.0, 0.5, 1.0}`, `ml in ml_0 / (1 + 0.10*alpha) + {-0.16, 0.0, +0.16}`.

## Footprint & Wall Time (locked engine >= `e17a5cf`, `6.6 core-h/model`, `PM_f32`)
- **18 fresh models (`~119 core-h`):** **`~1.9 h` on 64 cores (`~1.2 h` on 96 cores)**, `~75 GiB` peak RSS (`3 × 24.5 GiB`), `~100 GB` disk.

## Launch (main session only, after atomic swap `dynamite-prod-v2 -> dynamite-prod` & Wave 3 `lambda_rec`)
```bash
$W/launch.sh optb_ab_n12 "bash $W/dr4std/option_b_ab/run_option_b_ab.sh --kl-lambda <LAMBDA_REC> --total-cores 64"
```
Then score with Wave-3's measured `sigma_mc` and `kappa`:
```bash
ENV_mkl/bin/python $W/dr4std/option_b_ab/run_option_b_ab.py --score --sigma-mc <SIGMA_MC> --kappa <KAPPA>
```
