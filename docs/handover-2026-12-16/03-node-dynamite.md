# 03 — Node DYNAMITE forks, grid configs, node veldist checkout

Auditor section 03 of the 2026-12-16 handover inventory. Read-only audit, done 2026-12-16 18:00–18:30 UTC through
read-only ssh to astro-node-10, plus `ps` on nodes 10–13.
Node workspace: `W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat`.
Attribution: every commit carries the user's name (three spellings: "Peter Smith", "P. E. Smith", "pesmith").
Memory shows sanctioned user+Claude sessions on Dec 3–9 (dr4prod, dr4mge, smoke packs, stretch work), so items
are attributed **by date only**. Items dated Dec 3–9 are probably sanctioned; items dated Dec 10–16 match the Gemini
narrative in TASKS.md.

## 1. Summary

- **None of the December DYNAMITE code is on GitHub. It exists only on the node.** The forks form a local chain:
  `dynamite-6aa90a7` (GitHub pjs902/dynamite, feature/pm-fit-statistic) → `dynamite-pool` (1 commit, Dec 11) →
  `dynamite-turbo` (9 commits, Dec 12–13) → `dynamite-v2` (3 commits, Dec 16). Each fork's `origin` is the
  previous fork's local path. `gh api` returns "No commit found" for fcecd2f, e7596e8 and e704537 (VERIFIED).
  Total: about 13 commits and about 5,000 changed lines, including Fortran.
- **The live DR4 grid `dr4std/grid` mixes two orbit codes.**
  - Its `all_models.ecsv` has 184 models. The 52 models in iters 0–5 came from the legacy Fortran (`all_models.ecsv.bak_pre_turbo_52done`; counts 9+9+8+8+7+11 = 52).
  - The 132 models in iters 6–16 came from dynamite-turbo v3, which changes the potential interpolant and the integrator tolerance logic.
  - The best model (kinchi2 553,258) is from iter 12, i.e. turbo. The top 5 span about 2.1k in kinchi2.
  - Turbo-vs-legacy per-model differences are −1,064 to +1,033 (`run12_v3_summary.json`), and the claimed legacy seed-to-seed jitter is about 1.3k. **The ranking near the optimum is therefore inside code-change plus realisation noise.**
- **Gemini's `grid_v2` (config_v2.yaml + dynamite-v2) is labelled "Paper-1" but moves away from the agreed simple route in five ways.**
  - Ad hoc per-dataset χ² weights: veldist 8, lvm 8, rvs 8, gaia_pm 4, hst_pm 1. So kinchi2 is no longer a χ².
  - A new free M/L-segregation parameter, `alpha-seg`.
  - A new ridge form.
  - New intrinsic-mass rows with 0.2% shell errors, 5× tighter than the 1% production value. That approaches the near-equality stiffness the user dropped on Dec 8.
  - A coarser intrinsic grid: `quad_nth/nph` 20 → 8.
  - It also loosens `admm_tol` from 1e-10 to 1e-7.
- **The posterior machinery is new and not calibrated.**
  - `dr4std/inference/active_gp_inference*.py` (79 kB and 94 kB) runs a GP surrogate plus BAPE plus surrogate pocoMC.
  - It uses **χ² tempering T = max(T_floor, 1.5·σ_mc)**, with T_floor 1000, or 3000 for grid_v2.
  - It adds a Milky-Way tidal truncation (r_t = 2800″) to the escape prior.
  - Tempering by ≥1000 inflates widths by about √1000 ≈ 32× relative to Δχ² = 1. That conflicts with "calibrated uncertainties" unless it is justified explicitly.
- **The grid_v2 config header's own claims are contradicted by its benchmark** (`grid_v2_bench/benchmark_v2_audit.json`).
  - "Fix 1C verified ADMM optimal" is contradicted: bench_00 has `admm_success: false`, status "unknown", and stopped at 6000 iterations, the cap.
  - "0.4% shell err" is contradicted: the config sets 0.002. The achieved 40-shell mass ratios run 0.945–1.044, i.e. errors up to 5.6%.
  - One HST aperture's projected mass is off by 93% (`hst_max_abs_sb_err` 0.93; `hst_ap9_sb_ratio` 0.15).
- **The turbo speed-up is real, but "zero-physics-compromise" is CONTRADICTED as worded.** The turbo changes:
  - the potential interpolant: 640×64×64 trilinear became 320×56×32 C² tricubic, with BH and DM analytic;
  - the integrator: dithers inherit a tightened RTOL;
  - the PSF draws: a reused 65,536-value Gaussian pool;
  - the compiler flags: `-flto`.

  The run12 check (VERIFIED from `experiments/fitstat/speed/validation_data/run12_v3_summary.json`) shows:
  - 12 models, 2.41 h wall time, 0 failed orbits;
  - Spearman 1.0 across a 571k–882k kinchi2 range (a weak test);
  - mean Δkinchi2 −112, sample SD 638 (the claimed ±611 is presumably the population SD);
  - max |Δw_box| 0.0034.

  Small, but not zero.
- **Configs that align with the standing decisions:** every `dr4std/*` config drops `statistic: laplace` (it becomes
  diagonal histogram χ², which matches paper 1). They all keep library nE/nI2/nI3 at 30/25/20, dithering 3, the sBH, and BayesOpt with the escape prior.
  `dr4std/grid/config.yaml` is the closest to the gprun/prod base: the only science changes are DR4 inputs plus RVS, the Laplace keys removed,
  q 0.2–0.75 (the DR4-MGE re-expression) and ml 2.4–3.4.
- **Uncommitted work outside the forks:** `dynamite_analysis` has 10 modified files (+400/−34), including `escape_feasibility.py` (mtime Dec 14).
  `dynamite-escape-feasibility` has 1 modified file, a chi2_ext fix dated Nov 15 (pre-period). The node `veldist` checkout has 2 modified and 7 untracked files, all M/L-stretch/Laplace tooling dated Dec 5–9 (parked work).
- **Active jobs (`ps`, 18:24 UTC):** two `ENV_mkl` python jobs started about 41 min earlier, on node-11 (pid 2581096) and node-13 (pid 3364687). The timing matches `jobs/ab_gram_b0{0,1}_*.sh` (17:32/17:38), which run `ab_proto/ab_gram_study.py` on the grid_v2_bench config, including Laplace-row and "Godambe ncorr" variants. There is also a 1-day-old `ENV_mkl` job on node-11 (pid 1632855). I could not read the full args of any of the three (the nested ssh failed on the node's `usekeychain` config line), so their identity is UNVERIFIED.

## 2. Inventory

### 2a. Code forks

| item | path | what it is / does | date | evidence / status |
|---|---|---|---|---|
| dynamite-6aa90a7 (base) | `$W/dynamite-6aa90a7` | detached HEAD 6aa90a7 = GitHub pjs902/dynamite `feature/pm-fit-statistic` (Laplace PM work). Base of all Dec forks. Used for dr4grid R1 (`jobs/dr4grid.sh` PYTHONPATH) | Nov 19 | on GitHub (VERIFIED, gh api) |
| dynamite-pool | `$W/dynamite-pool`, branch `feature/pooled-orblib-chunks` fcecd2f; origin = local `dynamite-6aa90a7` | 1 commit on 6aa90a7: energy-graded box/tube chunking (`orblib_chunks.py` new, 189 lines), `PooledModelIterator` (shared chunk pool, pipelined capped NNLS), config keys. 5 files, +1316/−68. No change to the orbit physics in this commit. Used for dr4grid R2 (`jobs/dr4grid_r2.sh`) | Dec 11 16:00 | **not pushed** (gh: no commit) |
| dynamite-turbo | `$W/dynamite-turbo`, branch `feature/turbo-round` e7596e8; origin = local `dynamite-pool` | 9 commits on fcecd2f: ab3d782 (orbit integration, I/O, MGE, hybrid Gram; 12 files +1785/−600 incl. Fortran `interpolpotent.f90`, `dmpotent.f90`, `orblib_f_new_mirror.f90`, `dop853.f`), 6f5f552 (OpenMP C PM scatter, 40-shell intrinsic dsyrk), 3eadfe6, 1d60e41 (`qgrid_light_only`, 16× smaller qgrid), 326c4a6 (MKL threads in workers), ce29ca0 (exact-f64 NNLS: OMP potrs, row-major Gram), 5c684c2 ("interpolpotent v3": C² tricubic B-spline + analytic BH/DM), 8d35eb6 (uncompressed .dat done-flag), e7596e8 (.gitignore, `TURBO_NOTES.md`). New C library `dynamite/_fast_orblib.c` (~930 lines) + ctypes wrapper. Makefile adds `-flto` | Dec 12–13 | **not pushed** |
| dynamite-v2 | `$W/dynamite-v2`, branch `feature/grid-v2-fixes` e704537; origin = local `dynamite-turbo` | 3 commits on e7596e8: 7997ed5 (ridge_mode uniform_w, intrinsic_mass_mode shell_plus_outer_polar, ADMM meta in weights ecsv, dataset_weights; `weight_solvers.py` +294/−44, test 298 lines), ddd9a96 (MassSegregationMGE component, alpha-seg; physical_system +75, orblib +32, test 208 lines), e704537 (intrinsic_shell_rel_err knob; test asserts `libfast_orblib.so` loads) | Dec 16 04:29–09:57 | **not pushed**; clean worktree |
| dynamite-turbo-v2 | `$W/dynamite-turbo-v2` | `.git` is 3 kB with only `objects/pack`, no HEAD; tree has `legacy_fortran/`, `scripts/`, setup.py, requirements.txt only. Aborted clone, not a usable repo | Dec 12 22:50 | VERIFIED (ls) |
| turbo-v4-proto | `$W/turbo-v4-proto` | not a repo. Prototype benches: DPRKN8 integrators (`dprkn_integrators*.f90`), SIMD/L1 Fortran benches, NNLS zero-copy (`pack_strided_proto.c/.so`), multifidelity GP (`multifidelity_gp.py`, `mf_dith1/config_dith1.yaml`), EIM floor, n64 checks. Not referenced by any grid config | Dec 14 | ls only |
| fort_prof "v14_godmode" | `$W/dr4std/inv/fort_prof/src_v14_godmode` | standalone Fortran source used by `dr4std/inv/fort_val_v14/config_val.yaml` (legacy_settings.directory) | Dec 12 | predecessor of turbo Fortran (per TASKS.md); not diffed |
| dynamite-escape-feasibility | `/nexus/.../pesmith/dynamite-escape-feasibility`, branch `feature/escape-feasibility` 3a581f4 | the gprun/prod Fortran (`legacy_settings.directory` in gprun/config_stage3). 1 dirty file `dynamite/model_iterator.py`: chi2_ext `+=` becomes `=` (the comment cites sBH_GP_grid_v4, 2026-11-15) | file mtime Nov 15 | pre-period; uncommitted bug fix worth committing |
| dynamite_analysis | `/nexus/.../pesmith/dynamite_analysis` | imported by every grid config (`escape_feasibility.EscapeFeasibility`). No commits since Dec 1. 10 modified files, +400/−34 (escape, escape_feasibility, global_maps, profiles, relative, report, 4 tests). The `imbh_offset` feature in the diff is already used by gprun/config_stage3 (Nov 24), so at least part of this predates Dec 2 | escape_feasibility.py mtime Dec 14 | UNVERIFIED which hunks are Dec |
| older snapshots (pre-Dec-2, listed only) | `dynamite-2636fae` (Nov 19), `dynamite-6306848` (Nov 19), `dynamite-6aa90a7` (Nov 19), `dynamite-9835e9c` (Nov 18), `dynamite-fitstat` (2cd498b, Nov 16), `dynamite-losonly` (33ab210, Nov 18), `dynamite-rel` (a464c01, Nov 16) | Laplace-era detached snapshots | Nov 16–19 | not examined further |
| pocomc_pkgs | `$W/pocomc_pkgs` | isolated pocomc 1.2.6 + zuko install (per TASKS.md) on PYTHONPATH of grid_v2 jobs | Dec 13 | ls only |

### 2b. Configs (full flattened diffs vs `gprun/config_stage3.yaml` in Appendix A)

| config | date | science-relevant differences from gprun/config_stage3 (I/O paths, core counts and the BayesOpt→LegacyGridSearch single-model switches omitted here; all are in Appendix A) |
|---|---|---|
| `prod/config.yaml` | Nov 17 | no pm_laplace_rowspace_kappa / working_set; ncpus; warmup initial_guess; n_max_iter 100 |
| `regrid/config.yaml` | Nov 19 | ncpus; warmup; n_max_iter |
| `dr4prod/config.yaml` | Dec 3 | DR4 input pack; single fixed model (LegacyGridSearch, all params fixed at m_bh 1e4, ml 2.926, q 0.637); escape prior removed (irrelevant for 1 model) |
| `dr4mge/config.yaml`, `dr4mge_priv` | Dec 4 | as dr4prod + DR4-MGE input; q range 0.2–0.75, q 0.408 |
| `dr4mge_ml/config.yaml` | Dec 5 | as dr4mge + `reuse_orblib_across_ml: True`, 8 models, ml step 0.1. **M/L library reuse: parked 2026-12-09** |
| `dr4std/smokeA` | Dec 9 | DR4-MGE input, single fixed model, **Laplace statistic removed (diag)** |
| `dr4std/smokeB` | Dec 9 | as smokeA + new `rvs` BayesLOSVD set (dr4std pack) |
| `dr4std/grid/config.yaml` (= config_pooled.yaml values) | Dec 12 (pooled Dec 11) | DR4 grid input (5 sets incl. rvs); Laplace removed; q 0.2–0.75 (step 0.05/0.025); ml 2.4–3.4 (was 2.5–3.5); n_max_iter 10; PooledModelIterator with energy_graded chunking. **Closest to the agreed base.** |
| `dr4std/grid/config_turbo_v3.yaml` | Dec 13 | as grid + Fortran → `dynamite-turbo/legacy_fortran`; qgrid_light_only, defer compress, parallel_start_grid, mild_graded chunks; admm_precision float64, gram_active_cols, gram_syrk_dtype f64 |
| `dr4std/grid_v2/config_v2.yaml` | Dec 16 14:01 | as turbo_v3 plus: Fortran → dynamite-v2; **quad_nth/quad_nph 20 → 8**; bh m lo 3.5 → 2.0 (100 M☉); sbh mscale lo −0.30 → −0.60, rscale lo −0.30 → −0.0706 (≥0.85); **new `seg` MassSegregationMGE, alpha 0–2, mge_seg_limepy_d017.ecsv**; ml lo 2.1; admm_alpha 1.9 → 1.8, **admm_tol 1e-10 → 1e-7**, admm_rho 0.3, max_iters 6000; **dataset_weights gaia_pm 4, hst_pm 1, lvm 8, rvs 8, veldist 8**; ridge_lambda 0.03 (column_scaled) → **ridge_mode uniform_w, ridge_mu 1e5, cap 10**; **intrinsic_mass_mode shell_plus_outer_polar, core_r 15″, polar_floor 0.02, shell_rel_err 0.002**, small-shell 1e-6/0.02; escape fast_stars → `dr4std/inference/fast_stars_goold26.ecsv`; initial ml 2.75, alpha-seg 1.0. Launcher `grid_v2/run_dr4grid_v2.sh` runs active_gp_inference_v2 with T_floor 3000, tidal r_t 2800″, 180 models max |
| `dr4std/grid_v2_bench/config_bench_v2.yaml` | Dec 16 13:46 | as config_v2 but SpecificModels, alpha hi 1.5, admm_rho 0.1, admm_tol 5e-8, shell_rel_err 0.004 |
| `dr4std/ab_proto/p4_a/config_p4.yaml` | Dec 16 16:12 | as bench + **library changed**: logrmin −0.5 → 0.0, logrmax 3.7 → 3.65, nE 30 → 36, nI2 25 → 22, nI3 20 → 19; alpha 0 |
| `dr4std/counterfactuals/batch_d5250` (and d5494) | Dec 15 | turbo Fortran; **distance 5.494 → 5.25 kpc**; bh m 1.5–5.5; sbh mscale ±0.5–0.6; escape prior removed |
| `dr4std/kamann_proto/kam0{1,2,3}` | Dec 15–16 | turbo; **stellar mge_pot → mge_pot_kamann.ecsv** (M/L(r) variant); ml 1.8–3.6 |
| `dr4std/inv/fort_val_v14/config_val.yaml` | Dec 12 | Fortran → v14_godmode; 2-model validation |
| `dr4std/diagnostics/goold26_posterior_N69/cfg_goold26_{nw,avdm10}.yaml` | Dec 14 | turbo; as grid (escape-prior variants) |
| `dr4/*.yaml` | Dec 3 | the dataprep-addback clone that memory says was a mistake (superseded by dr4prod) |

### 2c. Result directories under `dr4std/` (ls / du --apparent-size; du timed out on some dirs twice)

| dir | mtime | size |
|---|---|---|
| ab_proto | Dec 16 17:33 | 2.9 G |
| counterfactuals | Dec 15 12:44 | 13 G |
| diag_cf01_vs_701 | Dec 15 08:42 | 12 K |
| diag_fix1ab | Dec 16 09:25 | 2.8 M (8 weight .npy) |
| diag_gaia_aniso | Dec 14 14:56 | 40 K |
| diag_v2_fixes | Dec 15 23:57 | empty |
| diagnostics | Dec 16 15:00 | 3.6 G |
| grid | Dec 13 20:53 | **1.2 T** (184 models, iters 0–16) |
| grid_v2 | Dec 16 05:50 | 78 K (staged only: no all_models.ecsv) |
| grid_v2_bench | Dec 16 14:26 | 48 G (3 models) |
| inference | Dec 16 05:41 | 32 M |
| inv | Dec 13 12:43 | not measured (du timeout) |
| kamann_proto | Dec 16 13:57 | not measured |
| option_b_ml | Dec 16 05:38 | not measured |
| pocomc | Dec 13 20:56 | not measured |
| smokeA / smokeB | Dec 9 | not measured |
| mkpack_grid.py | Dec 10 | 1.9 K |

### 2d. Node veldist checkout (`$W/veldist`, detached at bb498b9, Dec 1; local main 99739bf = origin/main)

9 dirty files, all M/L-stretch / Laplace / exact-solver tooling, dated Dec 5–9 (probably sanctioned sessions; the work is parked):

- **Modified:**
  - `experiments/fitstat/ml_stretch_compare.py`: env `ML0` replaces the hard-coded 2.965.
  - `experiments/fitstat/ml_stretch_exact.py`: allows the `/noise/` dirs, and an `XW=1` cross-weight mode that skips the solve-match assert.
- **Untracked:**
  - `diag_solve_one.py` (Dec 9): a standard-route diag re-solve; paper-1 compatible.
  - `dump_model_lvm.py` (Dec 8).
  - `hp_rescore.py` (Dec 9): h^p Laplace.
  - `ml_stretch_stardiff.py` (Dec 5).
  - `noise_finish.py` (Dec 6).
  - `stretch_r0_setup.sh` (Dec 8).
  - `stretch_us_pack.py` (Dec 8).

Several of these also appear as untracked files in the laptop repo (git status at session start).

## 3. Claims audit

| claim (source) | verdict | evidence |
|---|---|---|
| Dec forks are branches on the user's fork (implied by "release cleanup", TURBO_NOTES) | **CONTRADICTED** | `gh api repos/pjs902/dynamite/commits/{fcecd2f,e7596e8,e704537}` returns "No commit found". The remotes are local paths |
| "Zero-physics-compromise" (TURBO_NOTES.md:3) | **CONTRADICTED as worded** | `interpolpotent.f90`: `nRadius=640,nTheta=64,nPhi=64` becomes `320,56,32` C² B-spline; `orblib_f_new_mirror.f90` diff: `RTOL = integrator_dither_rtol` with `integrator_dither_rtol = min(..., RTOL)` after a retry; 65,536-entry Gaussian pool; Makefile `-flto`. The effects are small (next row) but not zero |
| run12: 12/12 models, 2.41 h, 0 failed orbits, Spearman 1.000000, Δkin −112 ± 611, max Δw_box 0.34%, shell L1 ≤ 0.0055 (TASKS.md:13–17) | **VERIFIED** (Δkin SD is 638 as sample SD) | recomputed from `experiments/fitstat/speed/validation_data/run12_v3_summary.json`: n=12, wall 2.408 h, failed 0, Spearman 1, mean −112.4, SD 638.1, range −1063.9 … +1032.7, max |dw_box| 0.00343, shell L1 0.0024–0.0055. Note: Spearman=1 is trivial here because kinchi2 spans 571k–882k |
| "strictly inside the unmodified Legacy realisation jitter (m06_legacy_rep1: d_kin = −1,302)" | UNVERIFIED | rep1 number not checked. If true, it means a 1.3k seed-noise floor on kinchi2, which matters for IMBH Δχ² claims |
| Force error 565× / 896× better (TURBO_NOTES, TASKS) | UNVERIFIED | `validation_data/force_err_{legacy,turbo}.txt` exist locally; not recomputed |
| Exact-f64 NNLS matches legacy to Δχ² +0.0013 on m06 | UNVERIFIED | no file located |
| Unit tests "21/21", "32/32 (12 skipped)", "36 passed / 10 skipped" (TASKS.md:7, 25, 213) | UNVERIFIED, mutually inconsistent | not run (read-only) |
| Pool commit: SHA-256 byte-identical across 6 streams on NGC6278 (TASKS.md:170) | UNVERIFIED | — |
| config_v2 header: "Fix 1C (verified ADMM optimal)" (`grid_v2/config_v2.yaml:3`) | **CONTRADICTED** | `grid_v2_bench/benchmark_v2_audit.json` bench_00_m100_const: `admm_status: unknown, admm_success: false, admm_iterations: 6000` (cap), elapsed 3874 s. bench_01: optimal at 4005 iter |
| config_v2 header: "exact 40-shell [0.4% err]" (`config_v2.yaml:2`) | **CONTRADICTED** | the config value is `intrinsic_shell_rel_err: 0.002` (0.2%). In the bench (0.004) the achieved `shell40_ratios` run 0.945–1.044 and `shell40_max_abs_err` is 0.050–0.056, so the shell rows are neither exact nor met to 0.4% |
| config_v2 header: "physical sBH (rscale-sbh ≥ 0.85)", "IMBH lower bound 100 M☉" | VERIFIED | rscale lo −0.07058 → 10^−0.07058 = 0.850; bh m lo 2.0 → 100 M☉ |
| config_v2 header: "kinchi2 in all_models.ecsv is weighted" | VERIFIED | `weight_solvers.py` (v2) `obs_kins_err = obs_kins_err / np.sqrt(ds_w)`; bench all_models kinchi2 689,498 vs `kinchi2_unweighted` 534,604 (bench_01) |
| MassSegregationMGE "alpha = 0 byte-identity" (ddd9a96 message) | VERIFIED in code, with a caveat | `scaled_mge` returns None at alpha ≤ 0, so the old path is used. **But** `orblib.py` switches the `parameters_pot.in` format from `%10.2f` to `%14.6f` for *all* Gaussians whenever seg is present, so alpha = 0 and alpha = 0⁺ write differently rounded stellar potentials. That is a discontinuity at the prior bound. Scaling is ml·alpha (Fortran multiplies by ml; `scaled_mge` multiplies by alpha only), so there is no ml² bug |
| "dr4grid turbo handoff … untouched live R5" (TASKS.md:22) | VERIFIED that the grid was switched afterwards | `all_models.ecsv.bak_pre_turbo_52done`; iters 6–16 = 132 models after it; `switch_to_turbo_v3.sh` copies config_turbo_v3 over config.yaml (but `grid/config.yaml` mtime Dec 12 shows the pooled content, so the switch may have gone through the BAPE runner rather than this script; UNVERIFIED which) |
| Active-GP synthetic validation: bias ≤ 0.10σ, width ratio 1.01–1.07 (TASKS.md:36) | UNVERIFIED | synthetic only; it says nothing about whether T-tempered real-data posteriors are calibrated |
| "Direct pocoMC ruled out quantitatively" (TASKS.md:30) | UNVERIFIED | — |
| "1,920 intrinsic cells with eim < 1e-12 generate ~37,000 of ~40,000 ridge penalty" (TASKS.md:19) | UNVERIFIED | the motivation for Fix 1A/1B; not checked |

## 4. Conflicts with standing decisions and with simplicity

1. **Ad hoc `dataset_weights` (grid_v2, bench, ab_proto).**
   - It multiplies four datasets' χ² by 4–8 relative to HST. The fitted weights, the kinchi2 and the M/L/IMBH surfaces all change, and the statistic is no longer a likelihood.
   - This is not "standard DYNAMITE histogram χ²" (paper-1 decision), and it is not simple to explain (HST-statistic-must-be-simple).
   - Choosing the weights ("Pareto") is a tuning knob that a referee will ask about. **Conflict.**
2. **χ² tempering T ≥ 1000–3000 in the GP posterior (`active_gp_inference*.py:1603–1607`, `run_dr4grid_v2.sh`).**
   - It replaces the agreed BayesOpt + escape-prior search with a new four-phase GP/BAPE/pocoMC inference layer.
   - Posterior widths are set by T, not by the data. That conflicts with "calibrated uncertainties" unless T is derived and validated on real noise (it is not; the validation is synthetic).
   - Large new methodology. **Conflict with simplicity.**
3. **`intrinsic_mass_mode: shell_plus_outer_polar` with shell errors of 0.2–0.4%.**
   - These are still quadratic penalties, not equalities, so the Dec 8 decision is not formally violated.
   - But the shell rows are 2.5–5× tighter than the 1% production `lum_intr_rel_err`. Inside 15″ only shell sums are constrained (the angular cells are dropped), and the polar floor is new.
   - That pushes toward the near-equality stiffness regime the user abandoned, and the benchmark shows it is not even met (5% shell errors, one unconverged ADMM).
   - New config surface: 6 keys. **Conflict with simplicity; NEEDS-TEST at best.**
4. **New free parameter `alpha-seg` (MassSegregationMGE, LIMEPY excess MGE).**
   - This adds a radially varying M/L to the paper-1 model. It is a physics extension, not a fix, and it enlarges the parameter space from 7 to 8 dimensions.
   - It is not in any standing decision. The memory's "population orbit models = DYNAMITE follow-up" suggests M/L structure belongs to the follow-up. **Conflict with simplicity.**
5. **The ridge form changed (`uniform_w`, μ = 1e5, cap 10) together with the looser `admm_tol` (1e-10 → 1e-7).**
   - The production `ridge_lambda 0.03` came from earlier sanctioned tuning. The change is not motivated by a paper-1 failure.
   - The looser tolerance contradicts "verified optimal".
6. **Intrinsic quadrature grid coarsened (`quad_nth/nph` 20 → 8, grid_v2).** This changes the mass constraint resolution without any recorded justification. **Conflict with the production base.**
7. **Production base drift.**
   - The memory rule says to copy gprun/config_stage3 and swap only the new set's files.
   - `dr4std/grid` does this (plus Laplace → diag, q range, ml range: acceptable).
   - `grid_v2` changes about 25 science keys, and `ab_proto/p4_a` also changes the orbit library (logr range, nE/nI2/nI3). **Conflict.**
8. **Turbo Fortran mid-grid.** The DR4 grid's 184 models come from two codes. Even with a small measured bias, that is not "one model, one code". **Simplicity and truth conflict.**
9. **Laplace/Godambe variants still being run** (`jobs/ab_gram_b00_r2.sh` variants `07_p2_lap_200` etc., `--ncorr-json ncorr_godambe.json`) after the 2026-12-09 "don't oscillate; Laplace is paper 2" decision. **Conflict.**
10. **Counterfactual distance 5.25 kpc and the Kamann M/L(r) MGE.** These are exploratory and not wrong in themselves, but they add more axes outside the paper-1 scope.
11. **Unpushed core code.**
    - Thirteen commits, including the Fortran and a C library, exist only on GPFS.
    - Some test code imports a node-only script path (`dev_tests/test_v2_option_b_ml.py` puts `$W/dr4std/inference` on sys.path to import `active_gp_inference_v2`), which couples the DYNAMITE tests to an analysis script.

Aligned with the decisions (for fairness):
- Laplace → diag in every dr4std config.
- DR4-MGE q range.
- The library resolution, sBH, dithering and action ICs kept in `dr4std/grid`.
- The pool/turbo I/O, Gram and threading changes are pure engineering and leave results bitwise or near-bitwise the same per the claims (partly verified above).

## 5. Verdicts

| item | verdict | why |
|---|---|---|
| dynamite-pool (chunking, PooledModelIterator) | KEEP (push to GitHub) | engineering only; was used for dr4grid R2 |
| dynamite-turbo I/O/Gram/threading/C NNLS (ce29ca0, 6f5f552, 326c4a6, 1d60e41, 8d35eb6) | KEEP, NEEDS-TEST | speed with claimed exactness; push; run the test suite once yourself |
| dynamite-turbo Fortran physics changes (ab3d782 interpolant/integrator, 5c684c2 interpolpotent v3, dither_rtol, PSF pool, -flto) | NEEDS-TEST | measured effect is small (ΔKin SD 638 over 12 models) but it is a code change; one code per paper grid |
| dr4std/grid (184-model mixed legacy/turbo grid) | NEEDS-TEST / SIMPLIFY | re-run the top few models under one code with ≥2 seeds before quoting a best model or Δχ² |
| dynamite-v2 Fix 1A (uniform_w ridge) | DROP for paper 1 | unmotivated change of a tuned production setting |
| dynamite-v2 Fix 1B (shell_plus_outer_polar, shell_rel_err) | DROP for paper 1 | 6 new knobs, near-equality stiffness, fails its own benchmark |
| dynamite-v2 Fix 1C (ADMM meta written into weights ecsv) | KEEP | harmless provenance; small |
| dynamite-v2 Fix 3b (dataset_weights) | DROP | not a χ², not simple, not the agreed statistic |
| MassSegregationMGE / alpha-seg | DROP for paper 1 (park for the follow-up) | new physics axis; the format discontinuity at alpha = 0 |
| grid_v2 config + run_dr4grid_v2.sh | DROP | combines every item above plus coarser quad grid and looser ADMM |
| active_gp_inference (GP/BAPE/pocoMC, χ² tempering, tidal escape wrapper) | DROP for paper 1 (or NEEDS-TEST if the user wants posteriors) | large new layer; T-set widths are not calibrated |
| ab_proto (A/B Gram study incl. Laplace/Godambe variants, p4 library change) | DROP | re-opens paper-2 statistics; changes the library |
| counterfactuals (D=5.25), kamann_proto (M/L(r) MGE) | DROP for paper 1 | exploratory axes |
| turbo-v4-proto, dynamite-turbo-v2 | DROP | prototypes / broken clone |
| dynamite-escape-feasibility dirty chi2_ext fix | KEEP (commit) | a real bug fix (`+=` double-counted) predating the period |
| dynamite_analysis 10 dirty files | NEEDS-TEST | uncommitted; part predates Dec 2; the Dec-14 delta is unknown |
| node veldist dirty files | KEEP as archive (parked M/L-stretch work); `diag_solve_one.py` is paper-1 useful | dated Dec 5–9, consistent with sanctioned sessions |

## 6. Open questions for the user

1. Do you want any of the Dec forks pushed? At minimum pool + turbo engineering; v2 probably not. Right now GPFS is the only copy.
2. Is a code switch mid-grid acceptable for the paper-1 DR4 grid? Or should the grid be re-run (or the top models re-integrated) under one code, legacy or turbo?
3. Is the "legacy realisation jitter ≈ 1.3k kinchi2" real? If so, how should IMBH Δχ² be quoted? This is a paper-1 truth question regardless of Gemini.
4. Did you sanction any of the following?
   - dataset weights;
   - alpha-seg / LIMEPY segregation;
   - the tidal-truncated escape prior (r_t = 2800″);
   - Goold+26 fast stars in the escape prior;
   - the GP-tempered posterior.

   If not, the paper-1 grid should be `dr4std/grid/config.yaml` semantics (plus RVS) with BayesOpt + escape prior as in gprun.
5. Should the RVS set (new `rvs` BayesLOSVD, Gaia DR4) be in paper 1? It entered at smokeB (Dec 9, probably sanctioned).
6. The 1-day-old job on node-11 (pid 1632855) and the two ab_gram jobs started about 41 min before 18:24 UTC on nodes 11 and 13 are still running. Kill them or let them finish? I did not touch them.

Not checked:
- I did not run any test or rebuild.
- I did not recompute the force-error, NNLS-match or synthetic-inference numbers.
- I did not read most of `_fast_orblib.c` or the full Fortran diffs. I only read the tolerance, interpolation and BH hunks.
- I did not diff `active_gp_inference.py` against v2.
- `du` for inv, kamann_proto, option_b_ml, pocomc, smokeA/B timed out.
- I did not read the full args of the running processes.
- I did not inspect the escape_feasibility Dec-14 delta beyond the first hunk.

## Appendix A — unfiltered flattened config diffs vs `gprun/config_stage3.yaml`

Generated on the node with `$W/.venv/bin/python` (yaml flatten, key-by-key compare; `'<absent>'` = key missing on that side).

```text
## prod/config.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> 'input/NGC5139_perstar_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> 'NGC5139_output/'
  legacy_settings.directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran' -> 'default'
  multiprocessing_settings.ncpus: 13 -> 24
  multiprocessing_settings.ncpus_weights: 3 -> 6
  multiprocessing_settings.total_cores: 52 -> 96
  parameter_space_settings.generator_settings.warmup_mode: 'sobol' -> 'initial_guess'
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 100
  parameter_space_settings.stopping_criteria.n_max_mods: 98 -> 180
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
## regrid/config.yaml
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/regrid/NGC5139_output/'
  legacy_settings.directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran' -> 'default'
  multiprocessing_settings.ncpus: 13 -> 24
  multiprocessing_settings.ncpus_weights: 3 -> 6
  multiprocessing_settings.total_cores: 52 -> 96
  parameter_space_settings.generator_settings.warmup_mode: 'sobol' -> 'initial_guess'
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 100
  parameter_space_settings.stopping_criteria.n_max_mods: 98 -> 180
## dr4prod/config.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4prod/input/NGC5139_perstar_dr4_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4prod/NGC5139_output/'
  multiprocessing_settings.ncpus: 13 -> 1
  multiprocessing_settings.ncpus_weights: 3 -> 1
  multiprocessing_settings.ncpus_weights_maxtasksperchild: 3 -> 1
  multiprocessing_settings.orblib_chunks: 2 -> 24
  multiprocessing_settings.total_cores: 52 -> 48
  parameter_space_settings.generator_settings.acquisition_type: 'qLogNEI' -> '<absent>'
  parameter_space_settings.generator_settings.batch_size: 12 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.imbh_offset: [-0.38, 0.41] -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_incumbent: 0.15865525393145707 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_propose: 0.022750131948179195 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.class: 'EscapeFeasibility' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.module: 'dynamite_analysis.escape_feasibility' -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.m-bh: 20000.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.mscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.p-stars: 0.99 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.rscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.u-stars: 0.999 -> '<absent>'
  parameter_space_settings.generator_settings.initial_step_size: 0.1 -> '<absent>'
  parameter_space_settings.generator_settings.n_initial_random: 24 -> '<absent>'
  parameter_space_settings.generator_settings.n_ml_per_config: 1 -> '<absent>'
  parameter_space_settings.generator_settings.n_orblib_configs: 12 -> '<absent>'
  parameter_space_settings.generator_settings.threshold_del_chi2_as_frac_of_sqrt2nobs: '<absent>' -> 0.1
  parameter_space_settings.generator_settings.trust_region: True -> '<absent>'
  parameter_space_settings.generator_settings.warmup_mode: 'sobol' -> '<absent>'
  parameter_space_settings.generator_type: 'BayesOptGenerator' -> 'LegacyGridSearch'
  parameter_space_settings.stopping_criteria.min_delta_chi2_abs: -50000 -> 0.5
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 1
  parameter_space_settings.stopping_criteria.n_max_mods: 98 -> 1
  system_components.bh.parameters.m.fixed: False -> True
  system_components.bh.parameters.m.value: 4.30103 -> 4.0
  system_components.sbh.parameters.mscale.fixed: False -> True
  system_components.sbh.parameters.mscale.value: 0.0 -> -0.03189116730868817
  system_components.sbh.parameters.rscale.fixed: False -> True
  system_components.sbh.parameters.rscale.value: 0.0 -> -0.07464417968153957
  system_components.stars.parameters.p.fixed: False -> True
  system_components.stars.parameters.p.value: 0.99 -> 0.9966549038887024
  system_components.stars.parameters.q.fixed: False -> True
  system_components.stars.parameters.q.value: 0.636076 -> 0.6373021471500396
  system_components.stars.parameters.u.fixed: False -> True
  system_components.stars.parameters.u.value: 0.999 -> 0.9997036831915379
  system_parameters.ml.fixed: False -> True
  system_parameters.ml.value: 3.065 -> 2.9257507920265198
## dr4mge/config.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/NGC5139_output/'
  multiprocessing_settings.ncpus: 13 -> 1
  multiprocessing_settings.ncpus_weights: 3 -> 1
  multiprocessing_settings.ncpus_weights_maxtasksperchild: 3 -> 1
  multiprocessing_settings.orblib_chunks: 2 -> 24
  multiprocessing_settings.total_cores: 52 -> 48
  parameter_space_settings.generator_settings.acquisition_type: 'qLogNEI' -> '<absent>'
  parameter_space_settings.generator_settings.batch_size: 12 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.imbh_offset: [-0.38, 0.41] -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_incumbent: 0.15865525393145707 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_propose: 0.022750131948179195 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.class: 'EscapeFeasibility' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.module: 'dynamite_analysis.escape_feasibility' -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.m-bh: 20000.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.mscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.p-stars: 0.99 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.rscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.u-stars: 0.999 -> '<absent>'
  parameter_space_settings.generator_settings.initial_step_size: 0.1 -> '<absent>'
  parameter_space_settings.generator_settings.n_initial_random: 24 -> '<absent>'
  parameter_space_settings.generator_settings.n_ml_per_config: 1 -> '<absent>'
  parameter_space_settings.generator_settings.n_orblib_configs: 12 -> '<absent>'
  parameter_space_settings.generator_settings.threshold_del_chi2_as_frac_of_sqrt2nobs: '<absent>' -> 0.1
  parameter_space_settings.generator_settings.trust_region: True -> '<absent>'
  parameter_space_settings.generator_settings.warmup_mode: 'sobol' -> '<absent>'
  parameter_space_settings.generator_type: 'BayesOptGenerator' -> 'LegacyGridSearch'
  parameter_space_settings.stopping_criteria.min_delta_chi2_abs: -50000 -> 0.5
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 1
  parameter_space_settings.stopping_criteria.n_max_mods: 98 -> 1
  system_components.bh.parameters.m.fixed: False -> True
  system_components.bh.parameters.m.value: 4.30103 -> 4.0
  system_components.sbh.parameters.mscale.fixed: False -> True
  system_components.sbh.parameters.mscale.value: 0.0 -> -0.03189116730868817
  system_components.sbh.parameters.rscale.fixed: False -> True
  system_components.sbh.parameters.rscale.value: 0.0 -> -0.07464417968153957
  system_components.stars.parameters.p.fixed: False -> True
  system_components.stars.parameters.p.value: 0.99 -> 0.9966549038887024
  system_components.stars.parameters.q.fixed: False -> True
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_components.stars.parameters.u.fixed: False -> True
  system_components.stars.parameters.u.value: 0.999 -> 0.9997036831915379
  system_parameters.ml.fixed: False -> True
  system_parameters.ml.value: 3.065 -> 2.9257507920265198
## dr4mge_ml/config.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge_ml/NGC5139_output/'
  multiprocessing_settings.ncpus: 13 -> 1
  multiprocessing_settings.ncpus_weights: 3 -> 2
  multiprocessing_settings.ncpus_weights_maxtasksperchild: 3 -> 1
  multiprocessing_settings.orblib_chunks: 2 -> 24
  multiprocessing_settings.total_cores: 52 -> 48
  parameter_space_settings.generator_settings.acquisition_type: 'qLogNEI' -> '<absent>'
  parameter_space_settings.generator_settings.batch_size: 12 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.imbh_offset: [-0.38, 0.41] -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_incumbent: 0.15865525393145707 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_propose: 0.022750131948179195 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.class: 'EscapeFeasibility' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.module: 'dynamite_analysis.escape_feasibility' -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.m-bh: 20000.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.mscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.p-stars: 0.99 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.rscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.u-stars: 0.999 -> '<absent>'
  parameter_space_settings.generator_settings.initial_step_size: 0.1 -> '<absent>'
  parameter_space_settings.generator_settings.n_initial_random: 24 -> '<absent>'
  parameter_space_settings.generator_settings.n_ml_per_config: 1 -> '<absent>'
  parameter_space_settings.generator_settings.n_orblib_configs: 12 -> '<absent>'
  parameter_space_settings.generator_settings.threshold_del_chi2_as_frac_of_sqrt2nobs: '<absent>' -> 0.1
  parameter_space_settings.generator_settings.trust_region: True -> '<absent>'
  parameter_space_settings.generator_settings.warmup_mode: 'sobol' -> '<absent>'
  parameter_space_settings.generator_type: 'BayesOptGenerator' -> 'LegacyGridSearch'
  parameter_space_settings.reuse_orblib_across_ml: False -> True
  parameter_space_settings.stopping_criteria.min_delta_chi2_abs: -50000 -> 0.5
  parameter_space_settings.stopping_criteria.n_max_mods: 98 -> 8
  system_components.bh.parameters.m.fixed: False -> True
  system_components.bh.parameters.m.value: 4.30103 -> 4.0
  system_components.sbh.parameters.mscale.fixed: False -> True
  system_components.sbh.parameters.mscale.value: 0.0 -> -0.03189116730868817
  system_components.sbh.parameters.rscale.fixed: False -> True
  system_components.sbh.parameters.rscale.value: 0.0 -> -0.07464417968153957
  system_components.stars.parameters.p.fixed: False -> True
  system_components.stars.parameters.p.value: 0.99 -> 0.9966549038887024
  system_components.stars.parameters.q.fixed: False -> True
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_components.stars.parameters.u.fixed: False -> True
  system_components.stars.parameters.u.value: 0.999 -> 0.9997036831915379
  system_parameters.ml.par_generator_settings.minstep: 0.1 -> 0.05
  system_parameters.ml.par_generator_settings.step: 0.2 -> 0.1
  system_parameters.ml.value: 3.065 -> 2.9257507920265198
## dr4mge_priv/config.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge_priv/NGC5139_output/'
  multiprocessing_settings.ncpus: 13 -> 1
  multiprocessing_settings.ncpus_weights: 3 -> 1
  multiprocessing_settings.ncpus_weights_maxtasksperchild: 3 -> 1
  multiprocessing_settings.orblib_chunks: 2 -> 24
  multiprocessing_settings.total_cores: 52 -> 48
  parameter_space_settings.generator_settings.acquisition_type: 'qLogNEI' -> '<absent>'
  parameter_space_settings.generator_settings.batch_size: 12 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.imbh_offset: [-0.38, 0.41] -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_incumbent: 0.15865525393145707 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_propose: 0.022750131948179195 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.class: 'EscapeFeasibility' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.module: 'dynamite_analysis.escape_feasibility' -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.m-bh: 20000.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.mscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.p-stars: 0.99 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.rscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.u-stars: 0.999 -> '<absent>'
  parameter_space_settings.generator_settings.initial_step_size: 0.1 -> '<absent>'
  parameter_space_settings.generator_settings.n_initial_random: 24 -> '<absent>'
  parameter_space_settings.generator_settings.n_ml_per_config: 1 -> '<absent>'
  parameter_space_settings.generator_settings.n_orblib_configs: 12 -> '<absent>'
  parameter_space_settings.generator_settings.threshold_del_chi2_as_frac_of_sqrt2nobs: '<absent>' -> 0.1
  parameter_space_settings.generator_settings.trust_region: True -> '<absent>'
  parameter_space_settings.generator_settings.warmup_mode: 'sobol' -> '<absent>'
  parameter_space_settings.generator_type: 'BayesOptGenerator' -> 'LegacyGridSearch'
  parameter_space_settings.stopping_criteria.min_delta_chi2_abs: -50000 -> 0.5
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 1
  parameter_space_settings.stopping_criteria.n_max_mods: 98 -> 1
  system_components.bh.parameters.m.fixed: False -> True
  system_components.bh.parameters.m.value: 4.30103 -> 4.0
  system_components.sbh.parameters.mscale.fixed: False -> True
  system_components.sbh.parameters.mscale.value: 0.0 -> -0.03189116730868817
  system_components.sbh.parameters.rscale.fixed: False -> True
  system_components.sbh.parameters.rscale.value: 0.0 -> -0.07464417968153957
  system_components.stars.parameters.p.fixed: False -> True
  system_components.stars.parameters.p.value: 0.99 -> 0.9966549038887024
  system_components.stars.parameters.q.fixed: False -> True
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_components.stars.parameters.u.fixed: False -> True
  system_components.stars.parameters.u.value: 0.999 -> 0.9997036831915379
  system_parameters.ml.fixed: False -> True
  system_parameters.ml.value: 3.065 -> 2.9257507920265198
## dr4std/smokeA/config.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4mge/input/NGC5139_perstar_dr4mge_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/smokeA/NGC5139_output/'
  multiprocessing_settings.ncpus: 13 -> 1
  multiprocessing_settings.ncpus_weights: 3 -> 1
  multiprocessing_settings.ncpus_weights_maxtasksperchild: 3 -> 1
  multiprocessing_settings.orblib_chunks: 2 -> 24
  multiprocessing_settings.total_cores: 52 -> 48
  parameter_space_settings.generator_settings.acquisition_type: 'qLogNEI' -> '<absent>'
  parameter_space_settings.generator_settings.batch_size: 12 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.imbh_offset: [-0.38, 0.41] -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_incumbent: 0.15865525393145707 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_propose: 0.022750131948179195 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.class: 'EscapeFeasibility' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.module: 'dynamite_analysis.escape_feasibility' -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.m-bh: 20000.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.mscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.p-stars: 0.99 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.rscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.u-stars: 0.999 -> '<absent>'
  parameter_space_settings.generator_settings.initial_step_size: 0.1 -> '<absent>'
  parameter_space_settings.generator_settings.n_initial_random: 24 -> '<absent>'
  parameter_space_settings.generator_settings.n_ml_per_config: 1 -> '<absent>'
  parameter_space_settings.generator_settings.n_orblib_configs: 12 -> '<absent>'
  parameter_space_settings.generator_settings.threshold_del_chi2_as_frac_of_sqrt2nobs: '<absent>' -> 0.1
  parameter_space_settings.generator_settings.trust_region: True -> '<absent>'
  parameter_space_settings.generator_settings.warmup_mode: 'sobol' -> '<absent>'
  parameter_space_settings.generator_type: 'BayesOptGenerator' -> 'LegacyGridSearch'
  parameter_space_settings.stopping_criteria.min_delta_chi2_abs: -50000 -> 0.5
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 1
  parameter_space_settings.stopping_criteria.n_max_mods: 98 -> 1
  system_components.bh.parameters.m.fixed: False -> True
  system_components.bh.parameters.m.value: 4.30103 -> 4.0
  system_components.sbh.parameters.mscale.fixed: False -> True
  system_components.sbh.parameters.mscale.value: 0.0 -> -0.03189116730868817
  system_components.sbh.parameters.rscale.fixed: False -> True
  system_components.sbh.parameters.rscale.value: 0.0 -> -0.07464417968153957
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.parameters.p.fixed: False -> True
  system_components.stars.parameters.p.value: 0.99 -> 0.9966549038887024
  system_components.stars.parameters.q.fixed: False -> True
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_components.stars.parameters.u.fixed: False -> True
  system_components.stars.parameters.u.value: 0.999 -> 0.9997036831915379
  system_parameters.ml.fixed: False -> True
  system_parameters.ml.value: 3.065 -> 2.9257507920265198
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
## dr4std/smokeB/config.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/smokeB/input/NGC5139_dr4std_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/smokeB/NGC5139_output/'
  multiprocessing_settings.ncpus: 13 -> 1
  multiprocessing_settings.ncpus_weights: 3 -> 1
  multiprocessing_settings.ncpus_weights_maxtasksperchild: 3 -> 1
  multiprocessing_settings.orblib_chunks: 2 -> 24
  multiprocessing_settings.total_cores: 52 -> 48
  parameter_space_settings.generator_settings.acquisition_type: 'qLogNEI' -> '<absent>'
  parameter_space_settings.generator_settings.batch_size: 12 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.imbh_offset: [-0.38, 0.41] -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_incumbent: 0.15865525393145707 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_propose: 0.022750131948179195 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.class: 'EscapeFeasibility' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.module: 'dynamite_analysis.escape_feasibility' -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.m-bh: 20000.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.mscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.p-stars: 0.99 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.rscale-sbh: 1.0 -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.u-stars: 0.999 -> '<absent>'
  parameter_space_settings.generator_settings.initial_step_size: 0.1 -> '<absent>'
  parameter_space_settings.generator_settings.n_initial_random: 24 -> '<absent>'
  parameter_space_settings.generator_settings.n_ml_per_config: 1 -> '<absent>'
  parameter_space_settings.generator_settings.n_orblib_configs: 12 -> '<absent>'
  parameter_space_settings.generator_settings.threshold_del_chi2_as_frac_of_sqrt2nobs: '<absent>' -> 0.1
  parameter_space_settings.generator_settings.trust_region: True -> '<absent>'
  parameter_space_settings.generator_settings.warmup_mode: 'sobol' -> '<absent>'
  parameter_space_settings.generator_type: 'BayesOptGenerator' -> 'LegacyGridSearch'
  parameter_space_settings.stopping_criteria.min_delta_chi2_abs: -50000 -> 0.5
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 1
  parameter_space_settings.stopping_criteria.n_max_mods: 98 -> 1
  system_components.bh.parameters.m.fixed: False -> True
  system_components.bh.parameters.m.value: 4.30103 -> 4.0
  system_components.sbh.parameters.mscale.fixed: False -> True
  system_components.sbh.parameters.mscale.value: 0.0 -> -0.03189116730868817
  system_components.sbh.parameters.rscale.fixed: False -> True
  system_components.sbh.parameters.rscale.value: 0.0 -> -0.07464417968153957
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.rvs.aperturefile: '<absent>' -> 'rvs_veldist_aperture.dat'
  system_components.stars.kinematics.rvs.binfile: '<absent>' -> 'rvs_veldist_bins.dat'
  system_components.stars.kinematics.rvs.datafile: '<absent>' -> 'rvs_veldist_kinematics.ecsv'
  system_components.stars.kinematics.rvs.type: '<absent>' -> 'BayesLOSVD'
  system_components.stars.kinematics.rvs.weight: '<absent>' -> 1.0
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.parameters.p.fixed: False -> True
  system_components.stars.parameters.p.value: 0.99 -> 0.9966549038887024
  system_components.stars.parameters.q.fixed: False -> True
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_components.stars.parameters.u.fixed: False -> True
  system_components.stars.parameters.u.value: 0.999 -> 0.9997036831915379
  system_parameters.ml.fixed: False -> True
  system_parameters.ml.value: 3.065 -> 2.9257507920265198
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
## dr4std/grid/config.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/'
  multiprocessing_settings.modeliterator: 'SplitModelIterator' -> 'PooledModelIterator'
  multiprocessing_settings.ncpus: 13 -> 12
  multiprocessing_settings.orblib_box_chunk_weights: '<absent>' -> 'energy_graded'
  multiprocessing_settings.orblib_box_chunks: '<absent>' -> 24
  multiprocessing_settings.orblib_chunks: 2 -> 1
  multiprocessing_settings.orblib_mkl_threads: '<absent>' -> 16
  multiprocessing_settings.orblib_tube_chunks: '<absent>' -> 4
  multiprocessing_settings.orblib_workers: '<absent>' -> 64
  multiprocessing_settings.total_cores: 52 -> 64
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> 2.955
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> 0.4084044281358937
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 10
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.rvs.aperturefile: '<absent>' -> 'rvs_veldist_aperture.dat'
  system_components.stars.kinematics.rvs.binfile: '<absent>' -> 'rvs_veldist_bins.dat'
  system_components.stars.kinematics.rvs.datafile: '<absent>' -> 'rvs_veldist_kinematics.ecsv'
  system_components.stars.kinematics.rvs.type: '<absent>' -> 'BayesLOSVD'
  system_components.stars.kinematics.rvs.weight: '<absent>' -> 1.0
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.par_generator_settings.minstep: 0.02 -> 0.025
  system_components.stars.parameters.q.par_generator_settings.step: 0.04 -> 0.05
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_parameters.ml.par_generator_settings.hi: 3.5 -> 3.4
  system_parameters.ml.par_generator_settings.lo: 2.5 -> 2.4
  system_parameters.ml.value: 3.065 -> 2.955
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
## dr4std/grid/config_pooled.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/'
  multiprocessing_settings.modeliterator: 'SplitModelIterator' -> 'PooledModelIterator'
  multiprocessing_settings.ncpus: 13 -> 12
  multiprocessing_settings.orblib_box_chunk_weights: '<absent>' -> 'energy_graded'
  multiprocessing_settings.orblib_box_chunks: '<absent>' -> 24
  multiprocessing_settings.orblib_chunks: 2 -> 1
  multiprocessing_settings.orblib_mkl_threads: '<absent>' -> 16
  multiprocessing_settings.orblib_tube_chunks: '<absent>' -> 4
  multiprocessing_settings.orblib_workers: '<absent>' -> 64
  multiprocessing_settings.total_cores: 52 -> 64
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> 2.955
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> 0.4084044281358937
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 10
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.rvs.aperturefile: '<absent>' -> 'rvs_veldist_aperture.dat'
  system_components.stars.kinematics.rvs.binfile: '<absent>' -> 'rvs_veldist_bins.dat'
  system_components.stars.kinematics.rvs.datafile: '<absent>' -> 'rvs_veldist_kinematics.ecsv'
  system_components.stars.kinematics.rvs.type: '<absent>' -> 'BayesLOSVD'
  system_components.stars.kinematics.rvs.weight: '<absent>' -> 1.0
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.par_generator_settings.minstep: 0.02 -> 0.025
  system_components.stars.parameters.q.par_generator_settings.step: 0.04 -> 0.05
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_parameters.ml.par_generator_settings.hi: 3.5 -> 3.4
  system_parameters.ml.par_generator_settings.lo: 2.5 -> 2.4
  system_parameters.ml.value: 3.065 -> 2.955
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
## dr4std/grid/config_turbo_v3.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/'
  legacy_settings.directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo/legacy_fortran'
  multiprocessing_settings.defer_orblib_compress: '<absent>' -> True
  multiprocessing_settings.keep_uncompressed_orblib: '<absent>' -> False
  multiprocessing_settings.modeliterator: 'SplitModelIterator' -> 'PooledModelIterator'
  multiprocessing_settings.ncpus: 13 -> 12
  multiprocessing_settings.orblib_box_chunk_weights: '<absent>' -> 'mild_graded'
  multiprocessing_settings.orblib_box_chunks: '<absent>' -> 16
  multiprocessing_settings.orblib_chunks: 2 -> 1
  multiprocessing_settings.orblib_mkl_threads: '<absent>' -> 16
  multiprocessing_settings.orblib_tube_chunks: '<absent>' -> 12
  multiprocessing_settings.orblib_workers: '<absent>' -> 64
  multiprocessing_settings.parallel_start_grid: '<absent>' -> True
  multiprocessing_settings.qgrid_light_only: '<absent>' -> True
  multiprocessing_settings.total_cores: 52 -> 64
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> 2.955
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> 0.4084044281358937
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 10
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.rvs.aperturefile: '<absent>' -> 'rvs_veldist_aperture.dat'
  system_components.stars.kinematics.rvs.binfile: '<absent>' -> 'rvs_veldist_bins.dat'
  system_components.stars.kinematics.rvs.datafile: '<absent>' -> 'rvs_veldist_kinematics.ecsv'
  system_components.stars.kinematics.rvs.type: '<absent>' -> 'BayesLOSVD'
  system_components.stars.kinematics.rvs.weight: '<absent>' -> 1.0
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.par_generator_settings.minstep: 0.02 -> 0.025
  system_components.stars.parameters.q.par_generator_settings.step: 0.04 -> 0.05
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_parameters.ml.par_generator_settings.hi: 3.5 -> 3.4
  system_parameters.ml.par_generator_settings.lo: 2.5 -> 2.4
  system_parameters.ml.value: 3.065 -> 2.955
  weight_solver_settings.admm_precision: '<absent>' -> 'float64'
  weight_solver_settings.gram_active_cols: '<absent>' -> True
  weight_solver_settings.gram_syrk_dtype: '<absent>' -> 'float64'
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
## dr4std/grid_v2/config_v2.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v2/input/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v2/NGC5139_output/'
  legacy_settings.directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-v2/legacy_fortran'
  multiprocessing_settings.defer_orblib_compress: '<absent>' -> True
  multiprocessing_settings.keep_uncompressed_orblib: '<absent>' -> False
  multiprocessing_settings.modeliterator: 'SplitModelIterator' -> 'PooledModelIterator'
  multiprocessing_settings.ncpus: 13 -> 12
  multiprocessing_settings.orblib_box_chunk_weights: '<absent>' -> 'mild_graded'
  multiprocessing_settings.orblib_box_chunks: '<absent>' -> 16
  multiprocessing_settings.orblib_chunks: 2 -> 1
  multiprocessing_settings.orblib_mkl_threads: '<absent>' -> 16
  multiprocessing_settings.orblib_tube_chunks: '<absent>' -> 12
  multiprocessing_settings.orblib_workers: '<absent>' -> 64
  multiprocessing_settings.parallel_start_grid: '<absent>' -> True
  multiprocessing_settings.qgrid_light_only: '<absent>' -> True
  multiprocessing_settings.total_cores: 52 -> 64
  orblib_settings.quad_nph: 20 -> 8
  orblib_settings.quad_nth: 20 -> 8
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inference/fast_stars_goold26.ecsv'
  parameter_space_settings.generator_settings.initial_guess.alpha-seg: '<absent>' -> 1.0
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> 2.75
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> 0.4084044281358937
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 10
  system_components.bh.parameters.m.par_generator_settings.lo: 3.5 -> 2.0
  system_components.sbh.parameters.mscale.par_generator_settings.lo: -0.30103 -> -0.60206
  system_components.sbh.parameters.rscale.par_generator_settings.lo: -0.30103 -> -0.07058
  system_components.seg.include: '<absent>' -> True
  system_components.seg.mge_pot: '<absent>' -> 'mge_seg_limepy_d017.ecsv'
  system_components.seg.parameters.alpha.LaTeX: '<absent>' -> '$\\alpha_{\\mathrm{seg}}$'
  system_components.seg.parameters.alpha.fixed: '<absent>' -> False
  system_components.seg.parameters.alpha.logarithmic: '<absent>' -> False
  system_components.seg.parameters.alpha.par_generator_settings.hi: '<absent>' -> 2.0
  system_components.seg.parameters.alpha.par_generator_settings.lo: '<absent>' -> 0.0
  system_components.seg.parameters.alpha.par_generator_settings.minstep: '<absent>' -> 0.05
  system_components.seg.parameters.alpha.par_generator_settings.step: '<absent>' -> 0.25
  system_components.seg.parameters.alpha.value: '<absent>' -> 1.0
  system_components.seg.type: '<absent>' -> 'MassSegregationMGE'
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.rvs.aperturefile: '<absent>' -> 'rvs_veldist_aperture.dat'
  system_components.stars.kinematics.rvs.binfile: '<absent>' -> 'rvs_veldist_bins.dat'
  system_components.stars.kinematics.rvs.datafile: '<absent>' -> 'rvs_veldist_kinematics.ecsv'
  system_components.stars.kinematics.rvs.type: '<absent>' -> 'BayesLOSVD'
  system_components.stars.kinematics.rvs.weight: '<absent>' -> 1.0
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.par_generator_settings.minstep: 0.02 -> 0.025
  system_components.stars.parameters.q.par_generator_settings.step: 0.04 -> 0.05
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_parameters.ml.par_generator_settings.hi: 3.5 -> 3.4
  system_parameters.ml.par_generator_settings.lo: 2.5 -> 2.1
  system_parameters.ml.value: 3.065 -> 2.955
  weight_solver_settings.admm_alpha: 1.9 -> 1.8
  weight_solver_settings.admm_max_iters: '<absent>' -> 6000
  weight_solver_settings.admm_precision: '<absent>' -> 'float64'
  weight_solver_settings.admm_rho: '<absent>' -> 0.3
  weight_solver_settings.admm_tol: 1e-10 -> 1e-07
  weight_solver_settings.dataset_weights.gaia_pm: '<absent>' -> 4.0
  weight_solver_settings.dataset_weights.hst_pm: '<absent>' -> 1.0
  weight_solver_settings.dataset_weights.lvm: '<absent>' -> 8.0
  weight_solver_settings.dataset_weights.rvs: '<absent>' -> 8.0
  weight_solver_settings.dataset_weights.veldist: '<absent>' -> 8.0
  weight_solver_settings.gram_active_cols: '<absent>' -> True
  weight_solver_settings.gram_syrk_dtype: '<absent>' -> 'float64'
  weight_solver_settings.intrinsic_core_r_arcsec: '<absent>' -> 15.0
  weight_solver_settings.intrinsic_mass_mode: '<absent>' -> 'shell_plus_outer_polar'
  weight_solver_settings.intrinsic_polar_floor_rel: '<absent>' -> 0.02
  weight_solver_settings.intrinsic_shell_rel_err: '<absent>' -> 0.002
  weight_solver_settings.intrinsic_small_shell_rel_err: '<absent>' -> 0.02
  weight_solver_settings.intrinsic_small_shell_thresh: '<absent>' -> 1e-06
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
  weight_solver_settings.ridge_lambda: 0.03 -> '<absent>'
  weight_solver_settings.ridge_mode: '<absent>' -> 'uniform_w'
  weight_solver_settings.ridge_mu: '<absent>' -> 100000.0
  weight_solver_settings.ridge_mu_cap: '<absent>' -> 10.0
## dr4std/grid_v2_bench/config_bench_v2.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v2_bench/input/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid_v2_bench/NGC5139_output/'
  legacy_settings.directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-v2/legacy_fortran'
  multiprocessing_settings.defer_orblib_compress: '<absent>' -> True
  multiprocessing_settings.keep_uncompressed_orblib: '<absent>' -> False
  multiprocessing_settings.modeliterator: 'SplitModelIterator' -> 'PooledModelIterator'
  multiprocessing_settings.ncpus: 13 -> 3
  multiprocessing_settings.orblib_box_chunk_weights: '<absent>' -> 'mild_graded'
  multiprocessing_settings.orblib_box_chunks: '<absent>' -> 16
  multiprocessing_settings.orblib_chunks: 2 -> 1
  multiprocessing_settings.orblib_mkl_threads: '<absent>' -> 16
  multiprocessing_settings.orblib_tube_chunks: '<absent>' -> 12
  multiprocessing_settings.orblib_workers: '<absent>' -> 48
  multiprocessing_settings.parallel_start_grid: '<absent>' -> True
  multiprocessing_settings.qgrid_light_only: '<absent>' -> True
  multiprocessing_settings.total_cores: 52 -> 48
  orblib_settings.quad_nph: 20 -> 8
  orblib_settings.quad_nth: 20 -> 8
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inference/fast_stars_goold26.ecsv'
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> 2.955
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> 0.4084044281358937
  parameter_space_settings.generator_type: 'BayesOptGenerator' -> 'SpecificModels'
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 10
  system_components.bh.parameters.m.par_generator_settings.lo: 3.5 -> 2.0
  system_components.sbh.parameters.mscale.par_generator_settings.lo: -0.30103 -> -0.60206
  system_components.sbh.parameters.rscale.par_generator_settings.lo: -0.30103 -> -0.07058
  system_components.seg.include: '<absent>' -> True
  system_components.seg.mge_pot: '<absent>' -> 'mge_seg_limepy_d017.ecsv'
  system_components.seg.parameters.alpha.LaTeX: '<absent>' -> '$\\alpha_{\\mathrm{seg}}$'
  system_components.seg.parameters.alpha.fixed: '<absent>' -> False
  system_components.seg.parameters.alpha.logarithmic: '<absent>' -> False
  system_components.seg.parameters.alpha.par_generator_settings.hi: '<absent>' -> 1.5
  system_components.seg.parameters.alpha.par_generator_settings.lo: '<absent>' -> 0.0
  system_components.seg.parameters.alpha.par_generator_settings.minstep: '<absent>' -> 0.05
  system_components.seg.parameters.alpha.par_generator_settings.step: '<absent>' -> 0.25
  system_components.seg.parameters.alpha.value: '<absent>' -> 1.0
  system_components.seg.type: '<absent>' -> 'MassSegregationMGE'
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.rvs.aperturefile: '<absent>' -> 'rvs_veldist_aperture.dat'
  system_components.stars.kinematics.rvs.binfile: '<absent>' -> 'rvs_veldist_bins.dat'
  system_components.stars.kinematics.rvs.datafile: '<absent>' -> 'rvs_veldist_kinematics.ecsv'
  system_components.stars.kinematics.rvs.type: '<absent>' -> 'BayesLOSVD'
  system_components.stars.kinematics.rvs.weight: '<absent>' -> 1.0
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.par_generator_settings.minstep: 0.02 -> 0.025
  system_components.stars.parameters.q.par_generator_settings.step: 0.04 -> 0.05
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_parameters.ml.par_generator_settings.hi: 3.5 -> 3.4
  system_parameters.ml.par_generator_settings.lo: 2.5 -> 2.1
  system_parameters.ml.value: 3.065 -> 2.955
  weight_solver_settings.admm_alpha: 1.9 -> 1.8
  weight_solver_settings.admm_max_iters: '<absent>' -> 6000
  weight_solver_settings.admm_precision: '<absent>' -> 'float64'
  weight_solver_settings.admm_rho: '<absent>' -> 0.1
  weight_solver_settings.admm_tol: 1e-10 -> 5e-08
  weight_solver_settings.dataset_weights.gaia_pm: '<absent>' -> 4.0
  weight_solver_settings.dataset_weights.hst_pm: '<absent>' -> 1.0
  weight_solver_settings.dataset_weights.lvm: '<absent>' -> 8.0
  weight_solver_settings.dataset_weights.rvs: '<absent>' -> 8.0
  weight_solver_settings.dataset_weights.veldist: '<absent>' -> 8.0
  weight_solver_settings.gram_active_cols: '<absent>' -> True
  weight_solver_settings.gram_syrk_dtype: '<absent>' -> 'float64'
  weight_solver_settings.intrinsic_core_r_arcsec: '<absent>' -> 15.0
  weight_solver_settings.intrinsic_mass_mode: '<absent>' -> 'shell_plus_outer_polar'
  weight_solver_settings.intrinsic_polar_floor_rel: '<absent>' -> 0.02
  weight_solver_settings.intrinsic_shell_rel_err: '<absent>' -> 0.004
  weight_solver_settings.intrinsic_small_shell_rel_err: '<absent>' -> 0.02
  weight_solver_settings.intrinsic_small_shell_thresh: '<absent>' -> 1e-06
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
  weight_solver_settings.ridge_lambda: 0.03 -> '<absent>'
  weight_solver_settings.ridge_mode: '<absent>' -> 'uniform_w'
  weight_solver_settings.ridge_mu: '<absent>' -> 100000.0
  weight_solver_settings.ridge_mu_cap: '<absent>' -> 10.0
## dr4std/ab_proto/p4_a/config_p4.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/ab_proto/p4_a/input/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/ab_proto/p4_a/NGC5139_output/'
  legacy_settings.directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-v2/legacy_fortran'
  multiprocessing_settings.defer_orblib_compress: '<absent>' -> True
  multiprocessing_settings.keep_uncompressed_orblib: '<absent>' -> False
  multiprocessing_settings.modeliterator: 'SplitModelIterator' -> 'PooledModelIterator'
  multiprocessing_settings.ncpus: 13 -> 2
  multiprocessing_settings.ncpus_weights: 3 -> 2
  multiprocessing_settings.orblib_box_chunk_weights: '<absent>' -> 'mild_graded'
  multiprocessing_settings.orblib_box_chunks: '<absent>' -> 16
  multiprocessing_settings.orblib_chunks: 2 -> 1
  multiprocessing_settings.orblib_mkl_threads: '<absent>' -> 16
  multiprocessing_settings.orblib_tube_chunks: '<absent>' -> 12
  multiprocessing_settings.orblib_workers: '<absent>' -> 32
  multiprocessing_settings.parallel_start_grid: '<absent>' -> True
  multiprocessing_settings.qgrid_light_only: '<absent>' -> True
  multiprocessing_settings.total_cores: 52 -> 32
  orblib_settings.logrmax: 3.7 -> 3.65
  orblib_settings.logrmin: -0.5 -> 0.0
  orblib_settings.nE: 30 -> 36
  orblib_settings.nI2: 25 -> 22
  orblib_settings.nI3: 20 -> 19
  orblib_settings.quad_nph: 20 -> 8
  orblib_settings.quad_nth: 20 -> 8
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inference/fast_stars_goold26.ecsv'
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> 2.955
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> 0.4084044281358937
  parameter_space_settings.generator_type: 'BayesOptGenerator' -> 'SpecificModels'
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 10
  system_components.bh.parameters.m.par_generator_settings.lo: 3.5 -> 2.0
  system_components.sbh.parameters.mscale.par_generator_settings.lo: -0.30103 -> -0.60206
  system_components.sbh.parameters.rscale.par_generator_settings.lo: -0.30103 -> -0.07058
  system_components.seg.include: '<absent>' -> True
  system_components.seg.mge_pot: '<absent>' -> 'mge_seg_limepy_d017.ecsv'
  system_components.seg.parameters.alpha.LaTeX: '<absent>' -> '$\\alpha_{\\mathrm{seg}}$'
  system_components.seg.parameters.alpha.fixed: '<absent>' -> False
  system_components.seg.parameters.alpha.logarithmic: '<absent>' -> False
  system_components.seg.parameters.alpha.par_generator_settings.hi: '<absent>' -> 2.0
  system_components.seg.parameters.alpha.par_generator_settings.lo: '<absent>' -> 0.0
  system_components.seg.parameters.alpha.par_generator_settings.minstep: '<absent>' -> 0.05
  system_components.seg.parameters.alpha.par_generator_settings.step: '<absent>' -> 0.25
  system_components.seg.parameters.alpha.value: '<absent>' -> 0.0
  system_components.seg.type: '<absent>' -> 'MassSegregationMGE'
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.rvs.aperturefile: '<absent>' -> 'rvs_veldist_aperture.dat'
  system_components.stars.kinematics.rvs.binfile: '<absent>' -> 'rvs_veldist_bins.dat'
  system_components.stars.kinematics.rvs.datafile: '<absent>' -> 'rvs_veldist_kinematics.ecsv'
  system_components.stars.kinematics.rvs.type: '<absent>' -> 'BayesLOSVD'
  system_components.stars.kinematics.rvs.weight: '<absent>' -> 1.0
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.par_generator_settings.minstep: 0.02 -> 0.025
  system_components.stars.parameters.q.par_generator_settings.step: 0.04 -> 0.05
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_parameters.ml.par_generator_settings.hi: 3.5 -> 3.4
  system_parameters.ml.par_generator_settings.lo: 2.5 -> 2.1
  system_parameters.ml.value: 3.065 -> 2.955
  weight_solver_settings.admm_alpha: 1.9 -> 1.8
  weight_solver_settings.admm_max_iters: '<absent>' -> 4000
  weight_solver_settings.admm_precision: '<absent>' -> 'float64'
  weight_solver_settings.admm_rho: '<absent>' -> 0.3
  weight_solver_settings.admm_tol: 1e-10 -> 1e-07
  weight_solver_settings.dataset_weights.gaia_pm: '<absent>' -> 4.0
  weight_solver_settings.dataset_weights.hst_pm: '<absent>' -> 1.0
  weight_solver_settings.dataset_weights.lvm: '<absent>' -> 8.0
  weight_solver_settings.dataset_weights.rvs: '<absent>' -> 8.0
  weight_solver_settings.dataset_weights.veldist: '<absent>' -> 8.0
  weight_solver_settings.gram_active_cols: '<absent>' -> True
  weight_solver_settings.gram_syrk_dtype: '<absent>' -> 'float64'
  weight_solver_settings.intrinsic_core_r_arcsec: '<absent>' -> 15.0
  weight_solver_settings.intrinsic_mass_mode: '<absent>' -> 'shell_plus_outer_polar'
  weight_solver_settings.intrinsic_polar_floor_rel: '<absent>' -> 0.02
  weight_solver_settings.intrinsic_shell_rel_err: '<absent>' -> 0.004
  weight_solver_settings.intrinsic_small_shell_rel_err: '<absent>' -> 0.02
  weight_solver_settings.intrinsic_small_shell_thresh: '<absent>' -> 1e-06
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
  weight_solver_settings.ridge_lambda: 0.03 -> '<absent>'
  weight_solver_settings.ridge_mode: '<absent>' -> 'uniform_w'
  weight_solver_settings.ridge_mu: '<absent>' -> 100000.0
  weight_solver_settings.ridge_mu_cap: '<absent>' -> 10.0
## dr4std/counterfactuals/batch_d5250/config_cf.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/counterfactuals/input_D525/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/counterfactuals/batch_d5250/NGC5139_output/'
  legacy_settings.directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo/legacy_fortran'
  multiprocessing_settings.defer_orblib_compress: '<absent>' -> True
  multiprocessing_settings.keep_uncompressed_orblib: '<absent>' -> False
  multiprocessing_settings.modeliterator: 'SplitModelIterator' -> 'PooledModelIterator'
  multiprocessing_settings.ncpus: 13 -> 2
  multiprocessing_settings.ncpus_weights: 3 -> 1
  multiprocessing_settings.ncpus_weights_maxtasksperchild: 3 -> 4
  multiprocessing_settings.orblib_box_chunk_weights: '<absent>' -> 'mild_graded'
  multiprocessing_settings.orblib_box_chunks: '<absent>' -> 16
  multiprocessing_settings.orblib_chunks: 2 -> 1
  multiprocessing_settings.orblib_mkl_threads: '<absent>' -> 16
  multiprocessing_settings.orblib_tube_chunks: '<absent>' -> 12
  multiprocessing_settings.orblib_workers: '<absent>' -> 32
  multiprocessing_settings.parallel_start_grid: '<absent>' -> True
  multiprocessing_settings.qgrid_light_only: '<absent>' -> True
  multiprocessing_settings.total_cores: 52 -> 32
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.imbh_offset: [-0.38, 0.41] -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_incumbent: 0.15865525393145707 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_propose: 0.022750131948179195 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.class: 'EscapeFeasibility' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.module: 'dynamite_analysis.escape_feasibility' -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> 2.955
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> 0.4084044281358937
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 10
  system_attributes.distMPc: 0.005494 -> 0.00525
  system_components.bh.parameters.m.par_generator_settings.hi: 5.0 -> 5.5
  system_components.bh.parameters.m.par_generator_settings.lo: 3.5 -> 1.5
  system_components.sbh.parameters.mscale.par_generator_settings.hi: 0.30103 -> 0.6
  system_components.sbh.parameters.mscale.par_generator_settings.lo: -0.30103 -> -0.5
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.rvs.aperturefile: '<absent>' -> 'rvs_veldist_aperture.dat'
  system_components.stars.kinematics.rvs.binfile: '<absent>' -> 'rvs_veldist_bins.dat'
  system_components.stars.kinematics.rvs.datafile: '<absent>' -> 'rvs_veldist_kinematics.ecsv'
  system_components.stars.kinematics.rvs.type: '<absent>' -> 'BayesLOSVD'
  system_components.stars.kinematics.rvs.weight: '<absent>' -> 1.0
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.par_generator_settings.minstep: 0.02 -> 0.025
  system_components.stars.parameters.q.par_generator_settings.step: 0.04 -> 0.05
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_parameters.ml.par_generator_settings.hi: 3.5 -> 3.4
  system_parameters.ml.par_generator_settings.lo: 2.5 -> 2.4
  system_parameters.ml.value: 3.065 -> 2.955
  weight_solver_settings.admm_precision: '<absent>' -> 'float64'
  weight_solver_settings.gram_active_cols: '<absent>' -> True
  weight_solver_settings.gram_syrk_dtype: '<absent>' -> 'float64'
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
## dr4std/kamann_proto/kam03_wide/config_kamann.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/kamann_proto/kam03_wide/input/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/kamann_proto/kam03_wide/NGC5139_output/'
  legacy_settings.directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo/legacy_fortran'
  multiprocessing_settings.defer_orblib_compress: '<absent>' -> False
  multiprocessing_settings.keep_uncompressed_orblib: '<absent>' -> True
  multiprocessing_settings.modeliterator: 'SplitModelIterator' -> 'PooledModelIterator'
  multiprocessing_settings.ncpus: 13 -> 1
  multiprocessing_settings.ncpus_weights: 3 -> 1
  multiprocessing_settings.orblib_box_chunk_weights: '<absent>' -> 'mild_graded'
  multiprocessing_settings.orblib_box_chunks: '<absent>' -> 16
  multiprocessing_settings.orblib_chunks: 2 -> 1
  multiprocessing_settings.orblib_mkl_threads: '<absent>' -> 16
  multiprocessing_settings.orblib_tube_chunks: '<absent>' -> 12
  multiprocessing_settings.orblib_workers: '<absent>' -> 32
  multiprocessing_settings.parallel_start_grid: '<absent>' -> True
  multiprocessing_settings.qgrid_light_only: '<absent>' -> True
  multiprocessing_settings.total_cores: 52 -> 32
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.imbh_offset: [-0.38, 0.41] -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_incumbent: 0.15865525393145707 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.args.p_propose: 0.022750131948179195 -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.class: 'EscapeFeasibility' -> '<absent>'
  parameter_space_settings.generator_settings.escape_feasibility.module: 'dynamite_analysis.escape_feasibility' -> '<absent>'
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> 2.955
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> 0.4084044281358937
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 10
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.rvs.aperturefile: '<absent>' -> 'rvs_veldist_aperture.dat'
  system_components.stars.kinematics.rvs.binfile: '<absent>' -> 'rvs_veldist_bins.dat'
  system_components.stars.kinematics.rvs.datafile: '<absent>' -> 'rvs_veldist_kinematics.ecsv'
  system_components.stars.kinematics.rvs.type: '<absent>' -> 'BayesLOSVD'
  system_components.stars.kinematics.rvs.weight: '<absent>' -> 1.0
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.mge_pot: 'mge.ecsv' -> 'mge_pot_kamann.ecsv'
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.par_generator_settings.minstep: 0.02 -> 0.025
  system_components.stars.parameters.q.par_generator_settings.step: 0.04 -> 0.05
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_parameters.ml.par_generator_settings.hi: 3.5 -> 3.6
  system_parameters.ml.par_generator_settings.lo: 2.5 -> 1.8
  system_parameters.ml.value: 3.065 -> 2.955
  weight_solver_settings.admm_precision: '<absent>' -> 'float64'
  weight_solver_settings.gram_active_cols: '<absent>' -> True
  weight_solver_settings.gram_syrk_dtype: '<absent>' -> 'float64'
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
## dr4std/inv/fort_val_v14/config_val.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/fort_val_v14/NGC5139_output/'
  legacy_settings.directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/fort_prof/src_v14_godmode'
  multiprocessing_settings.modeliterator: 'SplitModelIterator' -> 'PooledModelIterator'
  multiprocessing_settings.ncpus: 13 -> 2
  multiprocessing_settings.ncpus_weights: 3 -> 2
  multiprocessing_settings.orblib_box_chunk_weights: '<absent>' -> 'energy_graded'
  multiprocessing_settings.orblib_box_chunks: '<absent>' -> 24
  multiprocessing_settings.orblib_chunks: 2 -> 1
  multiprocessing_settings.orblib_mkl_threads: '<absent>' -> 16
  multiprocessing_settings.orblib_tube_chunks: '<absent>' -> 4
  multiprocessing_settings.orblib_workers: '<absent>' -> 56
  multiprocessing_settings.total_cores: 52 -> 56
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> 2.955
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> 0.4084044281358937
  parameter_space_settings.generator_type: 'BayesOptGenerator' -> 'LegacyGridSearch'
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 1
  parameter_space_settings.stopping_criteria.n_max_mods: 98 -> 2
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.rvs.aperturefile: '<absent>' -> 'rvs_veldist_aperture.dat'
  system_components.stars.kinematics.rvs.binfile: '<absent>' -> 'rvs_veldist_bins.dat'
  system_components.stars.kinematics.rvs.datafile: '<absent>' -> 'rvs_veldist_kinematics.ecsv'
  system_components.stars.kinematics.rvs.type: '<absent>' -> 'BayesLOSVD'
  system_components.stars.kinematics.rvs.weight: '<absent>' -> 1.0
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.par_generator_settings.minstep: 0.02 -> 0.025
  system_components.stars.parameters.q.par_generator_settings.step: 0.04 -> 0.05
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_parameters.ml.par_generator_settings.hi: 3.5 -> 3.4
  system_parameters.ml.par_generator_settings.lo: 2.5 -> 2.4
  system_parameters.ml.value: 3.065 -> 2.955
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'
## dr4std/diagnostics/goold26_posterior_N69/cfg_goold26_nw.yaml
  io_settings.input_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/'
  io_settings.output_directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/'
  legacy_settings.directory: '/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo/legacy_fortran'
  multiprocessing_settings.defer_orblib_compress: '<absent>' -> True
  multiprocessing_settings.keep_uncompressed_orblib: '<absent>' -> False
  multiprocessing_settings.modeliterator: 'SplitModelIterator' -> 'PooledModelIterator'
  multiprocessing_settings.ncpus: 13 -> 12
  multiprocessing_settings.orblib_box_chunk_weights: '<absent>' -> 'mild_graded'
  multiprocessing_settings.orblib_box_chunks: '<absent>' -> 16
  multiprocessing_settings.orblib_chunks: 2 -> 1
  multiprocessing_settings.orblib_mkl_threads: '<absent>' -> 16
  multiprocessing_settings.orblib_tube_chunks: '<absent>' -> 12
  multiprocessing_settings.orblib_workers: '<absent>' -> 64
  multiprocessing_settings.parallel_start_grid: '<absent>' -> True
  multiprocessing_settings.qgrid_light_only: '<absent>' -> True
  multiprocessing_settings.total_cores: 52 -> 64
  parameter_space_settings.generator_settings.escape_feasibility.args.fast_stars: '/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4/escape_restart/fast_stars.ecsv' -> '/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/diagnostics/fast_stars_goold26.ecsv'
  parameter_space_settings.generator_settings.escape_feasibility.args.imbh_offset: [-0.38, 0.41] -> [-0.372, 0.408]
  parameter_space_settings.generator_settings.initial_guess.ml: 3.065 -> 2.955
  parameter_space_settings.generator_settings.initial_guess.q-stars: 0.636076 -> 0.4084044281358937
  parameter_space_settings.stopping_criteria.n_max_iter: 6 -> 10
  system_components.stars.kinematics.gaia_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.hst_pm.statistic: 'laplace' -> '<absent>'
  system_components.stars.kinematics.rvs.aperturefile: '<absent>' -> 'rvs_veldist_aperture.dat'
  system_components.stars.kinematics.rvs.binfile: '<absent>' -> 'rvs_veldist_bins.dat'
  system_components.stars.kinematics.rvs.datafile: '<absent>' -> 'rvs_veldist_kinematics.ecsv'
  system_components.stars.kinematics.rvs.type: '<absent>' -> 'BayesLOSVD'
  system_components.stars.kinematics.rvs.weight: '<absent>' -> 1.0
  system_components.stars.kinematics.veldist.statistic: 'laplace' -> '<absent>'
  system_components.stars.parameters.q.par_generator_settings.hi: 0.83 -> 0.75
  system_components.stars.parameters.q.par_generator_settings.lo: 0.4 -> 0.2
  system_components.stars.parameters.q.par_generator_settings.minstep: 0.02 -> 0.025
  system_components.stars.parameters.q.par_generator_settings.step: 0.04 -> 0.05
  system_components.stars.parameters.q.value: 0.636076 -> 0.4084044281358937
  system_parameters.ml.par_generator_settings.hi: 3.5 -> 3.4
  system_parameters.ml.par_generator_settings.lo: 2.5 -> 2.4
  system_parameters.ml.value: 3.065 -> 2.955
  weight_solver_settings.admm_precision: '<absent>' -> 'float64'
  weight_solver_settings.gram_active_cols: '<absent>' -> True
  weight_solver_settings.gram_syrk_dtype: '<absent>' -> 'float64'
  weight_solver_settings.pm_laplace_reexpand: 1 -> '<absent>'
  weight_solver_settings.pm_laplace_rowspace_kappa: 10.0 -> '<absent>'
  weight_solver_settings.pm_laplace_working_set: 0.6 -> '<absent>'

```
