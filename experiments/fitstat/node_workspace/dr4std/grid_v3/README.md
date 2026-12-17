# Grid v3 (dr4std/grid_v3)

Production-ready configuration, generator, and strict pre-launch gate for omega Cen Paper 1 Grid v3 (`252 models = 21 batches of 12`). See `docs/handover-2026-12-16/26-optionb-gridv3-design.md` for full rationale and benchmarks.

## Files (node `$W/dr4std/grid_v3/`, mirrored in `veldist`)
- `stage_grid_v3.py`: regenerates `config_draft.yaml` from `dr4std/grid/config_turbo_v3.yaml` with all user-approved Grid v3 decisions. Retains TODO sentinels **only** for the three open experimental gates: Track-1 `ridge_kl_lambda`, Track-1 `intrinsic_mass_mode`, and Track-4 Option-B A/B `--seg-decision`.
- `config_draft.yaml`: staged draft configuration (refused by `check_grid_v3_gate.py` until all 3 TODOs are resolved).
- `check_grid_v3_gate.py`: strict pre-launch gate verifying zero TODOs, `$W/dynamite-prod` (`feature/production`) branch/commit & compiled Fortran executables, regulariser implementation (`pearson_kl_mrad`, `admm_rho`, `admm_polish_gap`), `pack_v2` manifest MD5s, PSF = 0 on every dataset, no dataset weights, no DM, no `escape_feasibility`, and clean output directory.
- `grid_v3_driver.py`: Fixed-Noise Basin-Targeted BAPE driver (48 Sobol + 72 BAPE `T=2000` + 120 BAPE `T=1000` + 12 pre-registered verification/replicas = 252 models; no escape cut, no pocoMC, fixed budget).
- `run_grid_v3.sh`: gated launcher (`check_grid_v3_gate.py` then `grid_v3_driver.py`).

## Decided settings (all applied by `stage_grid_v3.py`)
- **Code:** `$W/dynamite-prod` (`pjs902/dynamite feature/production`), `legacy_settings.directory: default`.
- **Regulariser:** `ridge_mode: pearson_kl_mrad`, `ridge_kl_prior: mass_radmass`, `ridge_kl_prior_floor: 1e-5`, `admm_rho: 0.3`, `admm_polish_gap: 1e-6` (`ridge_lambda` removed).
- **Priors:** `log10 M_BH in [2.0, 5.0]` (no-IMBH inside prior), `log10 mscale-sbh in [-0.3, 1.0]`, `log10 rscale-sbh in [-0.3, 0.5]`, `ml in [2.1, 3.4]`, `q [0.2, 0.75]`, `p [0.9, 0.999]`, `u [0.95, 0.9999]`.
- **7-D default:** `alpha_seg = 0` (`seg` omitted) unless the Option-B A/B (`dr4std/option_b_ab/`) passes its pre-registered adoption rule (`--seg-decision keep_8d` adds `MassSegregationMGE` with `alpha in [0, 1.5]`).
- **Invariants:** no dataset weights (all `1.0`), no DM (`dh.contributes_to_potential: false`), PSF = 0 for all datasets, no `escape_feasibility` block, `vesc.weight: 0.0`, `qgrid_light_only: true` for grid models (re-integrate final selected models with `false`).
- **Input:** `$W/dr4std/pack_v2/` (LVM automatically omitted if absent from `pack_v2`).
- **Output:** `$W/dr4std/grid_v3/NGC5139_output/`.

## Footprint & wall time (252 models, 64 cores)
- **DOP853 (production baseline, 2.41 h / 12 models, ~10% faster with v3-kl solve):** ~46–52 h wall (2.0 days), ~75 GB peak RSS, ~2.8 TB compressed disk (`~11 GB/model`).
- **DPRKN8 (if adopted by Track 5, ~1.7× faster integration → ~30% total CPU savings):** ~33–38 h wall (1.5 days), same RAM/disk.
- **8-D vs 7-D:** negligible per-model runtime difference (<1%; 6 spherical MGE terms in potential); budget stays 252 models (with ~15–20% higher basin epistemic SD in 8-D).

## Finalising & launching (main session only)
```bash
# 1. Regenerate final config once Track 1, Track 3 (pack_v2), and Option-B A/B finish:
ENV_mkl/bin/python $W/dr4std/grid_v3/stage_grid_v3.py \
  --kl-lambda <LAMBDA> --intrinsic-mass-mode <legacy|shell_plus_outer_polar> \
  --seg-decision <drop_7d|keep_8d> --input-dir $W/dr4std/pack_v2

# 2. Verify gate passes (must print GATE-PASS):
ENV_mkl/bin/python $W/dr4std/grid_v3/check_grid_v3_gate.py

# 3. Run astronodes precheck (64 cores, >=300 GB free RAM), then launch:
$W/launch.sh grid_v3_n12 "bash $W/dr4std/grid_v3/run_grid_v3.sh --sigma-mc <SIGMA_MC>"
```
