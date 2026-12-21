# 19. Grid v5 family C as an M_BH-dependent phaseflow-limepy dark-remnant sequence

Date 2026-12-21. Built and verified. Nothing launched, nothing committed. This implements doc 18 recommendation 1, which replaces the single 20k `pfcusp` shape of doc 14.

- Code is in `experiments/fitstat/paper1_grid_v5/family_c/`. The node copy is `$W/dr4std/imbh_diag/paper1_grid_v5/family_c/`.
- phaseflow-limepy was used read-only. A snapshot of HEAD 74b5f64 (`limepy_jax`, `real_world`, `real_world_data` and the converged profile npz) was copied to `family_c/pf_snapshot/` on the node, and every solve ran there.
- Tags: VERIFIED means measured here. CHOICE means a decision I made that the user can revisit.

## 1. What goes into the dark MGE (CHOICE, VERIFIED)

**Dark = NS + sBH (limepy species 11-14). The IMBH is not included: DYNAMITE carries it as its own Plummer point mass.**

WDs and all MS species stay in ml x light. The reason is measured. M(<r)/M_tot for the two WD bins matches the light-tracer bin (the heaviest MS bin, at the turn-off) to better than 1% of the enclosed mass at 3-300" (`build_pfseq.log`). The values at 10/30/100/300" are:

| tracer | 10" | 30" | 100" | 300" |
|---|---|---|---|---|
| light | 0.00020 | 0.0026 | 0.0512 | 0.3835 |
| WD | 0.00020 | 0.0025 | 0.0510 | 0.3826 |
| NS + sBH | 0.0086 | 0.0385 | 0.3005 | 0.8108 |

These are at M_BH = 20k. At M_BH = 0 the agreement is the same.

- The WD-minus-light difference is -11 Msun at 30" and -200 Msun at 100". The NS + sBH mass at the same radii is 1.6e4 and 1.2e5 Msun.
- Putting the WDs (1.27e6 Msun, 39% of M) into the dark MGE would therefore double-count mass that the free ml (2.1-3.4) already absorbs.
- NS adds 1.9e4 Msun (4.5% of the dark total). It is included because it is as segregated as the sBHs, not because it matters.

**Distance.** pf radii are converted to arcsec at pf's own D = 5430 pc, which keeps the profile fixed in angle. DYNAMITE then reads the arcsec values at 5494 pc. The normalisation is absorbed by mscale. Doc 09 had converted at 5494 pc, which differs by 1.2% in radius.

## 2. Sequence (VERIFIED)

- The base variant solves `joint_x` at all 17 profile optima (M_BH 0-45k) with the same forward call as doc 09 (`pf_solve_nodes.py`). All 17 converged.
- I added five frozen-structure nodes:
  - M_BH = 300, 1000 and 2000, using the 3k optimum's structure;
  - M_BH = 60k and 80k, using the 45k optimum's structure.
- The solve does not converge at 90k or 100k, so `pfseq.shape` clamps above 80k. The v5 prior reaches 1e5; this is a `shortcut:` in the code.
- The base dark total is 4.03-4.32e5 Msun, giving mscale_ref 4.0-4.3.
- **The fsbh46 variant** keeps the same structure parameters and lowers bh_ret_dyn by brentq (about 81% down to about 27%) until f_sBH = 4.6% (Baumgardt+19). The dark total becomes 1.64-1.69e5 Msun (mscale_ref about 1.65). All 22 nodes converged. **This is not a refit to the data.** M, phi0, g, delta, ra, rh and the IMF are held fixed, and the removed sBH mass goes to the other species through the fM renormalisation.

## 3. Interpolator and MGE (VERIFIED)

- `pfseq.shape(M_BH)` interpolates log[M_dark(<r)/M_dark,tot] linearly in x = log10(max(M_BH, 100)) between nodes. The M_BH = 0 node sits at x = 2.
- `pfseq.unit_mge(M_BH)` refits a positive spherical MGE to that shape: q = 0.9999, 34 knots at 0.02-1500", fit range 0.05-2000", NNLS on rho and M(<r), total 1e5 Msun at 5.494 kpc. The result is cached per M_BH.
- **MGE accuracy:** the worst |dM/M| over 0.3-1000" is **0.04%** across all 44 nodes.
- **End to end through DYNAMITE** (`verify_hook.py`):
  - The test loads the config, installs the hook, pickles the config to a forkserver worker, writes `parameters_pot.in` with DYNAMITE's own `create_fortran_input_orblib` (including its `%10.2f` rounding of I/ml), reads it back, and compares.
  - It covered M_BH = 500, 20k, 21k and 45k, with mscale 2-4 and rscale 1.0-1.1.
  - Agreement with the sequence is **2e-4 to 5e-4** in M(<r) over 0.3-1000", for both variants.
- **Interpolation error between nodes** (`check_interp.log`). I solved at off-node M_BH holding the structure of each bracketing node. Errors are given in M(<r):
  - 600, 1000, 1500 and 5000 Msun: 0-11% at 1" and at most 7% at 3" and beyond.
  - 21k and 40k: the two bracketing structures give -36% and +51% at 1". The interpolant sits between them.
  - 75k: +24% at 1".
- **So the error comes from the structure jumping between neighbouring profile optima, not from interpolating in M_BH.** Two examples:
  - M_dark(<10") is 3.49e3 at 20k but 2.45e3 at 22k (delta reaches its 0.49 cap at 20k, doc 18).
  - The 45k node is lower than both 35k and 60k.
- The GP will see these as small kinks in M_BH. For scale: 1e3 Msun at 10" is 5% of M_BH.

## 4. DYNAMITE hook (CHOICE: per-model profile through a component subclass)

DYNAMITE reads one `mge_pot` per config. I do not generate per-model or per-bin input files, because a single GP grid needs a single config.

- `pfseq.install(config, family)` swaps the sbh component's class to `PfSeqSBH`, a `StellarBlackHolesMGE` subclass. Its `scaled_mge(parset)` rebuilds the unit MGE at that model's `m-bh`, then applies mscale and rscale as before.
- DYNAMITE pickles the component to its forkserver workers, so the class must be importable there. `run_v5.sh` puts `family_c/` on PYTHONPATH (VERIFIED: the worker reports `PfSeqSBH`).
- Each model's `infil/parameters_pot.in` is the per-model record of the profile actually used.
- The config's `mge_pot` file, `mge_pfseq_<variant>_ref20k_unit1e5.ecsv`, is only the reference. It passes validation and is replaced per model.
- Hooks added:
  - `make_configs.py`: families `pfseq` and `pfseq46`.
  - `v5_driver.py`: `install` runs before the adapter is built and before any batch.
  - `fast_star_table._one` and `score_v5._score`: `pfseq.mges_for`, so the fast-star term uses the same M_BH-dependent dark mass. VERIFIED: at M_BH = 1e3 the pfseq term is 634 against 530 for pfcusp; at 2e4 and above they agree within 0.1.

**Parameters (CHOICE).** log10 mscale is free in [-0.3, 0.9] (0.5-7.9e5 Msun), so it covers both variants' mscale_ref. log10 rscale is in [-0.05, 0.05], a narrow +-12% radial nuisance. It is kept free because FastTerm requires every tabulated axis to be free. So the shape follows M_BH and the scale is a nuisance; doc 18's "fix mscale at the node mass" is not applied.

Configs: `config_pfseq{,46}_{prod,tail}_triax.yaml`. `--check` passes for pfseq prod and tail: the tail config has 5 sets including hst_core (23 apertures), and Sobol gives 120 feasible points. pfseq46 loads in `verify_hook`.

## 5. Launch (main session)

The commands use the tail pack, per the TASKS pre-registration:

```
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; D=$W/dr4std/imbh_diag/paper1_grid_v5
printf '%s\n' "bash $D/run_v5.sh table pfseq 48; bash $D/run_v5.sh table pfseq46 48" | ssh astro-node-1X "$W/launch.sh v5_pfseq_tables"
printf '%s\n' "bash $D/run_v5.sh grid config_pfseq_tail_triax.yaml" | ssh astro-node-1Y "$W/launch.sh v5_pfseq"
```

- **Fast-star tables:** 9,114 points x 5.2 s (measured) is about 13 core-h each, so about 17 min at 48 workers, using under 8 GB.
- **Grid:** as doc 14 family C, 288 models, about 1,900 core-h, about 13-15 h at 152 cores, with peak about 150 GB.
- **pfseq46** is a robustness row. Run it as `--n1 60 --n2 0 --n3 36 --n-verify 0` (96 models, about 650 core-h) or reweight to it later.
- **Reading the results:** `out_pfseq_tail_triax/all_models.ecsv`, then `run_v5.sh score` and `run_v5.sh post` exactly as for the other families.

## 6. Not checked

- No DYNAMITE model has been integrated with this family. Wall times are doc 14's.
- The fsbh46 variant is not refit, so its structure is the f_sBH = 12% optimum's.
- The nodes are phaseflow-limepy profile optima from a model whose D1 coverage test has not passed (doc 09). Doc 18's caveats apply: the u_sat bw_kha closure is uncalibrated, and there is no IMBH-driven sBH depletion.
- Clamping above 80k is untested against data.
- The structure kinks at 20-22k and 35-60k are not smoothed. Smoothing would be a modelling choice to make before launch.
