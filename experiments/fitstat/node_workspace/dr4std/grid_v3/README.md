# Grid v3 draft (dr4std/grid_v3)

Draft configuration for the next omega Cen DYNAMITE grid ("Grid v2" in TASKS.md queue item 4). It is staged
on the node and **has not been launched**. It carries two sentinel values, `TODO_audit_reg` and `TODO_lambda_rule`.
**They stop a run only on code that validates these keys.** dynamite-v2 validates `intrinsic_mass_mode` and
`ridge_mode`, but not `ridge_kl_*`. turbo-round reads none of them. A checkout without the ports below would
therefore run silently with **zero regularisation** (`ridge_lambda` is removed, and its default is 0.0) and with
legacy mass rows. Launch only through the gated command at the end of this file.

Files (node `$W/dr4std/grid_v3/`, mirrored here):
- `stage_grid_v3.py` loads `dr4std/grid/config_turbo_v3.yaml`, applies only the edits below, writes
  `config_draft.yaml`, builds `input/` and prints a key-by-key diff against the base config.
  Run it with `ENV_mkl/bin/python stage_grid_v3.py`. It is safe to re-run.
- `config_draft.yaml` is the output. The TODOs and the fallback are in its header comment.
- `input/` holds symlinks to the frozen production pack `dr4std/grid/input/NGC5139_dr4grid_xeast/`, with two
  exceptions: `lvm_kins.ecsv` is a real copy (PSF sigma 1.0 -> 0.0, the only line that differs, checked with
  `diff`), and `mge_seg_limepy_d017.ecsv` is copied from `dr4std/option_b_ml/`. The production file is
  md5-checked as unchanged.

Gemini's `dr4std/grid_v2/config_v2.yaml` was used for reference only. Its Pareto dataset weights, `uniform_w`
ridge, quad_nth/nph 8, M_BH lower bound of 100, sBH and ml range changes, Goold+26 fast-star table and ADMM
tolerance changes were all **not** adopted.

## Every difference from config_turbo_v3.yaml (printed by the stage script)

| key | turbo_v3 | draft | why |
|---|---|---|---|
| `io_settings.input_directory` | `dr4std/grid/input/NGC5139_dr4grid_xeast/` | `dr4std/grid_v3/input/` | Needed for the LVM PSF change; keeps the production pack untouched. |
| `io_settings.output_directory` | `dr4std/grid/NGC5139_output/` | `dr4std/grid_v3/NGC5139_output/` | Must not write into the 184-model production table. `grid_run.py`'s path assert still passes. |
| `legacy_settings.directory` | `$W/dynamite-turbo/legacy_fortran` | `default` | No external Fortran path. `default` resolves to `<checkout>/legacy_fortran` (config_reader.py:208), so the executables always come from the code on PYTHONPATH (feature/production-v3). |
| `system_components.seg` (new) | none | `MassSegregationMGE`, `mge_seg_limepy_d017.ecsv`, alpha in [0, 2], step 0.25 | Option-B M/L (next-grid-sanctioned). The potential gets ml·alpha·(spherical non-BH segregation excess from a multi-mass LIMEPY fit calibrated to oMEGACat eta(R)); the light does not. alpha = 0 is exactly constant M/L, so the old model is nested. alpha = 1 is the fiducial delta = 0.17 template (extra mass fraction 0.154); the delta = 0.12 and 0.23 templates carry 0.105 and 0.193. The upper bound of 2 is about 1.6x the high template. |
| `initial_guess.alpha-seg` (new) | none | 0.0 | Starts at the nested constant-M/L optimum. |
| `weight_solver_settings.ridge_lambda` | 0.03 | removed | Replaced by the decided regulariser (next row). Restoring 0.03 is the documented fallback. |
| `ridge_mode` / `ridge_kl_prior` / `ridge_kl_prior_floor` / `ridge_kl_lambda` (new) | none | `pearson_kl_mrad` / `mass_radmass` / 1e-5 / `TODO_lambda_rule` | User decision of 2026-12-17: quadratic KL, chi2 + lambda Σ w_k²/p_k with p_k = M_rad(E_k)/n_orbits(shell), added to the raw Gram, as in `audit_reg.py`. **Proposed key names that no code implements yet** (see "Code that feature/production-v3 must contain"). Adoption is pending audit_reg and the seed-replica re-solve. |
| `intrinsic_mass_mode` (new) | none (= legacy) | `TODO_audit_reg` | Decided by audit_reg. Candidates and their values are in the config header: (a) production 1%-per-cell rows; (b) fix1b, i.e. 40 shell rows + outer polar cells, shell 0.004, polar 0.02, core 15″. These are audit_reg's M_CTRL values, not config_v2's 0.002. |

## Unchanged, verified rather than assumed (asserted in the stage script)
- **No dataset weights.** All five kinematic sets have weight 1.0 and there is no `dataset_weights` key.
- **No dark matter.** NFW `contributes_to_potential: false`.
- **`qgrid_light_only: true` for grid models.** The *final selected models* must be re-integrated with it
  set to **false**, so that the full intrinsic moments (beta(r), intrinsic figures) exist. Fix 6 in 12-launch-plan.
- **PSF = 0 for HST, and Gaia too:** the turbo code hard-codes PSF 0 for every ProperMotions set
  (`dynamite/data.py:103-104`, `self.PSF = {'sigma':[0.0], ...}`). MUSE (`veldist_kinematics.ecsv`) and RVS
  are already 0 in their meta. Only LVM was 1.0. It is now 0, which also removes the LVM RNG chunk dependence
  (12-launch-plan fix 2).

## Code that feature/production-v3 must contain (the config fails loudly without it)
1. `MassSegregationMGE`: cherry-pick dynamite-v2 `ddd9a96` (physical_system, config_reader, orblib,
   model_iterator). Do **not** take `7997ed5` whole: it also brings `uniform_w` and `dataset_weights`.
2. If audit_reg picks fix1b: the `intrinsic_mass_mode: shell_plus_outer_polar` part of `7997ed5` plus
   `e704537` (the `intrinsic_shell_rel_err` knob). Check that its rows equal `ab_gram_study._add_mass_rows_to_gram`
   at M_CTRL (I did not verify this).
3. The quadratic-KL ridge: port `ab_gram_study.build_shell_prior_weights` plus the raw-Gram diagonal add from
   `audit_reg.py`. Read the prior from the model's `datfil/mass_radmass.ecsv` with the 1e-5 floor. The
   `m_rad[-1] >= 0.01` tail cap in ab_gram_study/audit_reg is untested: either drop it or state it.
   Store lambda and the penalty value at the solution in each model's weights metadata.
4. The 12-launch-plan fixes (random_gauss per-orbit reset, ADMM status in the weights file, stale-file guards, ...).
5. `data.py` must keep PSF 0 for proper motions.
6. The weight solver must raise on unknown `weight_solver_settings` keys, or at least on `ridge_mode`,
   `ridge_kl_*` and `intrinsic_*` values it does not implement.
7. The Fortran must be compiled inside the checkout, because `legacy_settings: default` points there. The
   random_gauss fix needs a rebuild anyway.

## Lambda rule (fill `TODO_lambda_rule` before looking at any M_BH comparison)
Take the smallest lambda in {1, 10, 100} for which all three hold:
- ADMM converges (rho 0.1, tol 5e-8) on all audit_reg models;
- the penalty at the solution is below realisation noise. **Which noise number to use is a user decision**,
  because the threshold sets lambda:
  - The coordinator reports about 170 kinchi2 per model at the optimum with the current code (rerun_top seed
    4243; I did not verify this). That gives σ_Δ ≈ √2·170 ≈ 240.
  - 07/08 record kinchi2 SD 3.0k over 5 seeds for one model, and 11-regularisation-imbh.md assumed σ_Δ of 0.7–1.8k.
  - The expected rad-KL penalty at lambda = 10 is about 220, so it passes at 240 only barely. The "flat over
    x10" test is also much stricter at 240 than at 1k;
- Δχ²_IMBH changes by less than σ_Δ between lambda/10 and lambda.

If no lambda passes, use the production-ridge fallback and report that the M_BH result depends on the regulariser.

## Decisions for the user
1. **ml lower bound (left at 2.4).** The total mass is pinned by the kinematics, so ml·(1 + 0.154·alpha) ≈ 2.955.
   At alpha = 2 that puts ml near 2.27, below the 2.4 floor, so the ml prior quietly truncates alpha above about 1.5.
   Recommendation: lower it to 2.1 (Gemini's value).
2. **alpha upper bound of 2.** The physically motivated alternative is [0, 1.5], about the high-delta template.
3. **Budget.** `n_max_mods: 98` / `n_max_iter: 10` were sized for 7 free parameters; the draft has 8.
4. **M_BH range left at 3.5–5.0 dex.** Queue item 3's low-mass fill (3–10k) sits inside it. Gemini's 2.0 floor was not adopted.
5. **Fast-star table left at the production `sBH_GP_grid_v4/escape_restart/fast_stars.ecsv`.** Switching to Goold+26 is a separate choice.
6. **HST pack.** `input/hst_veldist_*` still links to the production (circular add-back) pack. Replace those
   three links once the elliptical DR4 add-back exists (veldist docs/handover-2026-12-16/14-elliptical-addback-plan.md).

## Launch (main session only, after the TODOs are filled and the code exists)
Production footprint for comparison: 2.41 h per 12 models at 64 cores (turbo_v3 header). That is ~20 h for 98
models, before the extra dimension.
```
$W/launch.sh grid_v3 "cd $W/dr4std/grid_v3 && OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0 MKL_NUM_THREADS=16 PYTHONPATH=$W/dynamite-production-v3 /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u $W/dr4std/grid/grid_run.py $W/dr4std/grid_v3/config_draft.yaml"
```
`$W/dynamite-production-v3` is a placeholder for the feature/production-v3 checkout. Run the precheck first
(free memory, one 64-core node). The gate in front of the launch refuses to start while a TODO remains or the
ports are missing. Drop the `shell_plus_outer_polar` clause if audit_reg picks the production rows.
```
C=$W/dynamite-production-v3; F=$W/dr4std/grid_v3/config_draft.yaml
! grep -q TODO_ $F && grep -q pearson_kl_mrad $C/dynamite/weight_solvers.py && grep -q shell_plus_outer_polar $C/dynamite/weight_solvers.py && grep -q MassSegregationMGE $C/dynamite/physical_system.py && echo GATE-OK
```
