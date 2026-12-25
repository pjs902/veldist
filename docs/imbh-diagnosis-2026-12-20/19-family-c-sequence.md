# 19. Grid v5 family C as an M_BH-dependent phaseflow-limepy dark-remnant sequence

Date 2026-12-21. Built and verified; smoothed the same evening (section 7). Nothing launched. This implements doc 18 recommendation 1, which replaces the single 20k `pfcusp` shape of doc 14.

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
- The structure kinks at 20-22k and 35-60k: smoothed, see section 7. Sections 2-3 describe the original (raw) node set.

## 7. Smoothing the sequence (2026-12-21 evening; supersedes the node set of sections 2-3)

The user approved smoothing. The fix is at the source: the structure path in M_BH is re-derived and certified against the exact phaseflow-limepy objective. No filter is applied to the profiles. `pfseq_{base,fsbh46}.npz` and the two reference `.ecsv` files are rebuilt from it. The raw sequence is kept as `pfseq_*_raw.npz` and `mge_pfseq_*_ref20k_unit1e5_raw.ecsv`. Everything ran on astro-node-13, with the snapshot's own engine, data, bounds and objective (log_post of the repo's joint profile, Test 2).

### 7.1 Why the raw sequence kinks (VERIFIED)

- **The raw nodes are unconverged.** All 17 profile optima stopped with |grad| 0.9-6.8, against the repo's own tolerance of 1e-2 (`polish_profile_sweep`, maxiter 120). The phaseflow-limepy handoff already lists this as known.
- **Six continuation sweeps** (`pf_continuation.py`, `cont/{A,B,C}_{up,down}.npz`) were run to test this. They start from the 20k, 22k and 45k optima and go up and down a 32-point grid from 0 to 1e5. Each point is warm-started from its neighbour with tighter L-BFGS-B settings.
  - There is **one flat valley, not separate branches**.
  - Over 12-26k, points from different sweeps lie within 0.0-0.6 nat of each other in log_post but differ by up to 2 in phi0. For example, at 22k the sweeps give phi0 = 8.58 (A_up) and 6.67 (B_down), 0.5 nat apart; at 20k they give 8.61 and 6.80, 0.07 nat apart. log10_ra and log_M move with phi0.
  - Below 10k the sweeps agree to 0.03 nat and to a few percent in structure. From 28k up they agree again: phi0 falls smoothly to its 3.0 bound at 45k, and delta leaves its 0.49 cap above 45k.
- **L-BFGS-B stops wherever the valley floor is flat.** It mostly stops before maxiter with |grad| 0.2-15, which looks like line-search termination on a flat, slightly noisy objective (scf tol 1e-7). Even a warm-started sweep slides along the valley: A_up's phi0 jumps 8.58 -> 7.49 -> 6.15 over 22-28k.
- **So the data do not identify the structure along this valley at fixed M_BH, and the dark profile inherits that freedom.** The raw kinks (M_dark(<10") from 3.49e3 at 20k to 2.45e3 at 22k) are where each unconverged optimiser happened to stop. They are not physics and not interpolation error.
- **The raw 60k and 80k nodes were never fits.** They are the 45k optimum's structure (phi0 3.12, delta 0.49) solved at the higher M_BH, and the raw sequence was clamped above 80k.
  - The real optima there have delta of 0.35 (60k), 0.16 (80k) and 0.13 (100k), plus bh_ret_dyn at its 99.9 cap. Lower delta means much weaker mass segregation, so the NS+sBH profile is far less concentrated.
  - Hence the large changes in 7.3 at 52k-100k (-27% to -93% at 1").
  - These masses are 47-368 nat below the profile peak in this model.

### 7.2 Method (CHOICE, VERIFIED)

Since any point on the valley within the noise is an equally good member, I pick the smooth path through it and certify it (`pf_smooth_path.py`, `run_smooth.sh`):

1. Pool every sweep point within 1 nat of the best log_post at its M_BH.
2. Per parameter, take the likelihood-weighted mean (weights exp(lp - best)). The uncertainty is the weighted spread between sweeps, floored at 1% of the parameter's pooled range.
3. Fit a cubic smoothing spline in u = log10(max(M_BH, 100)), with weights 1/spread and s = 32, clipped to the fit bounds.
4. Evaluate the exact log_post on the path at all 32 M_BH.
5. Where the path is more than 0.5 nat below the best sweep (the repo's stated profile noise is 0.2-0.5 nat), run a penalised polish: -log_post + 0.5 sum((x - x_spline)/spread)^2, maxiter 100. This is an explicit continuity term, which keeps the point on the path. 21 of 32 points were polished, and every polished point stays within 1.13 spreads of the spline.
6. Solve the NS+sBH profile at each path point for both variants (`pf_solve_nodes.py --xfile`). fsbh46 lowers bh_ret_dyn at the same structure exactly as before, so the pfseq46 row stays consistent by construction. Then rebuild with `PFSEQ_NODES=nodes_cont/smooth build_pfseq.py`.

A smooth parametric fit of the profiles themselves was not needed. Every member is a self-consistent phaseflow-limepy model, so the profiles are monotone and physical by construction rather than by filtering.

**Cost in log_post (path minus best sweep, `cont/smooth.log`):**
- -0.37 at 300, 0.20 or better at 600 to 32.5k, and 0.14-0.46 at 35-70k.
- The path does better than the best sweep at 20-22k (+0.06 to +0.15), which is further evidence the sweeps there were unconverged.
- Only 80k (0.65) and 90k (0.53) exceed 0.5. Both sit 180-263 nat below the peak.

### 7.3 Change against the raw sequence (VERIFIED, `compare_pfseq.log`)

Smoothed/raw - 1 of M_dark(<r)/M_dark,tot for base, with the raw sequence interpolated at the new nodes:

| M_BH | 0.5" | 1" | 3" | 10" | 30" |
|---|---|---|---|---|---|
| 0 | +0.001 | +0.001 | +0.001 | +0.001 | -0.001 |
| 300 | +0.089 | +0.093 | +0.097 | +0.097 | +0.086 |
| 1000 | +0.031 | +0.034 | +0.040 | +0.043 | +0.039 |
| 3000 | -0.019 | -0.019 | -0.018 | -0.016 | -0.014 |
| 10000 | -0.019 | -0.019 | -0.016 | -0.006 | +0.006 |
| 16000 | -0.243 | -0.241 | -0.226 | -0.161 | -0.072 |
| 20000 | -0.456 | -0.451 | -0.423 | -0.289 | -0.104 |
| 21000 | -0.229 | -0.227 | -0.209 | -0.133 | -0.044 |
| 22000 | +0.128 | +0.127 | +0.119 | +0.084 | +0.032 |
| 28000 | -0.157 | -0.156 | -0.148 | -0.112 | -0.048 |
| 35000 | -0.199 | -0.198 | -0.194 | -0.165 | -0.096 |
| 45000 | +0.043 | +0.043 | +0.043 | +0.037 | +0.021 |
| 52000 | -0.272 | -0.272 | -0.268 | -0.249 | -0.209 |
| 60000 | -0.559 | -0.559 | -0.552 | -0.519 | -0.440 |
| 80000 | -0.933 | -0.931 | -0.925 | -0.890 | -0.803 |
| 100000 | -0.908 | -0.906 | -0.898 | -0.855 | -0.762 |

- **fsbh46** follows the same pattern: -0.36 at 1" at 20k, and -0.92 at 1" at 80k.
- **Dark-mass total:** it moves by 1.2% or less up to 30k, and by at most +14% at 80k. mscale is free in any case.
- **The biggest in-range change is the raw 20k node.** It was the high-phi0 extreme of the valley (M_dark(<1") = 229 Msun per 4.3e5 total). The path now passes mid-valley (127 Msun per 4.3e5 at 20k, 129 at 21k, 139 at 22k).
- **Base M_dark(<1", 10") in Msun along the path** (`build_pfseq_smooth.log`): 51/1.54e3 (10k), 127/2.51e3 (20k), 143/2.69e3 (26k), 109/2.15e3 (35k), 102/2.00e3 (45k), 91/1.73e3 (60k).

**Checks:**
- **Monotone** M_dark(<r) at all 32 nodes and 31 log-midpoints, for both variants.
- **Kinks:**
  - The worst leave-one-out interpolation error over 0.3-1000" drops from 0.636 to 0.127 (base) and from 0.561 to 0.152 (fsbh46). The largest values are now at 52-90k.
  - The steepest |d ln M(<1")/d log10 M_BH| drops from 15.3 to 5.5 (base) and from 10.6 to 7.2 (fsbh46).
- **MGE accuracy:** the worst error over 0.3-1000" is 0.05% at all 64 nodes.
- **End to end through DYNAMITE** (`verify_smooth.log`, `verify_hook.py` on both prod configs): agreement is **1.1e-4 to 5.6e-4** at M_BH = 500, 20k, 21k and 45k. Both runs end with a harmless forkserver temp-dir cleanup OSError on NFS, after all results are printed.
- **Node range:** 0-1e5 now matches the v5 prior, so the >80k clamp (`shortcut:`) is gone.

Figure: `family_c/figs/pfseq_smoothing.{pdf,png}`. (a) phi0 against M_BH: the sweep points within 1 nat, the raw optima and the smoothed path. (b) M_dark(<1") and M_dark(<10") as a fraction of the dark total, raw against smoothed. (c) The path's log_post deficit.

### 7.4 Not checked

- No pfseq fast-star tables or grid models existed before the rebuild, so nothing downstream needs rerunning. The section 5 launch commands are unchanged and now use the smoothed sequence.
- **The path is one choice within a flat valley.** The structure spread at fixed M_BH (e.g. M_dark(<1") between about 125 and 230 Msun per 4.3e5 at 20k, all within 0.5 nat) is a real model uncertainty of this family that the grid does not marginalise. mscale (free) and rscale (+-12%) absorb part of it.
- **The penalised polishes did not converge to tolerance** (|grad| 0.3-21). Their certification rests on the exact log_post value, not on the gradient.
- **The spline's smoothing level (s = number of nodes) was not varied.**
