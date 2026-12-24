# Audit 12: our additions to DYNAMITE

Auditor: fresh, read-only, 2026-12-24. **(V)** = I ran something; **(R)** = only read or reasoned.
Code: `/Users/pesmith/research/dynamite-wt-clean` (4bdc2b9), upstream 0bd10a9, node trees `dynamite-prod` and `dynamite-lin`.
Scripts and short outputs: `$N/tmp/audit26/12-dynamite/`. Main test model: `a5_lib38` row 2 (CMC remnants + 3e4 Msun, M/L 2.3).

## 1. Verdict

I found no error in the DYNAMITE code that changes a result: an orbit integrator, projection and histogram code written from scratch gives the same orbit histograms as the production library, and the frames, normalisation, float32 storage, rebinning and solver certificates hold.
The weak points are around the code: files are reused without checking what they were made with, the refits run on a patched tree that is not in any branch, and the light terms of the fit react to the black hole although no quoted D includes them.
About 70,000 lines were added and production needs a small part of them; doc 25's list of what to delete is right but not complete.

## 2. Findings, worst first

### F1. The fit pays for a black hole in the light terms, and D does not show it
- **Attacked:** scores read from the kinematic part only, while the weights minimise kinematics + light (`weight_solvers.py:2343-2375`, `shell_plus_outer_polar`).
- **Evidence (V, chkF, stored json files, mode fullreal), relative to CMC remnants without black hole (`a5_lib35` row 1, light chi2 259):**

| model (`a5_lib38`, M/L 2.3) | HST quadratic, R < 30" | all kinematics | light terms |
|---|---|---|---|
| + 1e4 | +11 | +35 | +40 |
| + 2e4 | +29 | +90 | +63 |
| + 3e4 | +46 | +133 | +105 |

- **Where it sits (V, chkG: light rebuilt from weights and orbit densities):** almost all in the angular cells outside 15" (345 of 364 for 3e4; 239 of 255 for the wide-remnant model without black hole, row 5). It is spread over all 23 shells. The radial shells are met to 0.1% (chi2 <= 0.1), the apertures give 16-19.
- **Part of it is the library, not the sky (V):** noise-free mocks fitted with the *true* potential give light chi2 0.1 with the same orbits, but 222 (no black hole) and 248 (black hole) with independent orbits. So most of the 255-364 on real data is the floor of the finite library.
- **Effect:** the light errors (1% per cell, 2% floor) are numbers we chose. A looser choice would let the black hole models fit the stars better and lower D; a tighter one would raise it. The size is unknown. The sign of the light terms is the same as that of D, so nothing here favours a black hole.
- **Severity:** weakens the 2e4 limit (already at the edge); unlikely to rescue 3e4. **Confidence:** high in the numbers, medium in the effect.
- **Decisive test (4 refits, not run):** `a5_lib35:1` and `a5_lib38:2` with `lum_intr_rel_err` and `intrinsic_polar_floor_rel` both x2 and both x0.5. *Pass:* D(3e4) - D(0) changes by < 4 each way. *Kill:* >= 8, or D falls below 16.

### F2. Reuse is guarded by too little: confirmed, and wider than doc 25 says
- **Attacked:** doc 25 "hash does not cover integrator, seed or bins (suspected)".
- **What is wrong (R, `orblib.py` ~391, `_orblib_parset_hash`):** confirmed. Also missing: `ml` (even with `reuse_orblib_across_ml: false`), accuracy, number of periods and samples, PSF, histogram width, the *contents* of the MGE, aperture and bin files, `logrmin/logrmax`, the light grid. A missing hash file is trusted once.
- Same hole one step later: `solve()` reuses any `orbit_weights.ecsv` in the folder without checking data, errors or solver settings. The `.dens.npz` cache checks only orbit count and file size (`orblib.py:2625-2636`).
- **Effect today: none found (V).** `a5_library.py` refuses an existing folder; in Grid v3 no light cache is older than its library (the caches in the refit folders were not compared).
- **Severity:** cosmetic for the present numbers, a real trap for the next grid with free p and a new density. **Confidence:** high.
- **Smallest fix:** one hash over the text of `parameters_pot.in`, `orblib.in`, all `infil` files, the integrator settings and the binary; store it beside the library *and* in the weight file; stop if it differs or is missing. *Pass:* changing any one of them forces a stop.

### F3. The production refits run on code that is in no branch
- **Evidence (V):** `dynamite-prod` = 95bff4e, clean. `dynamite-lin` = 95bff4e + uncommitted changes in `_mf_nnls.cpp/.py`; their diff equals `dynamite_lin.patch` in the veldist repo (md5 8e35e459...). `feature/cleanup` has the four bug fixes but not the patch, so no tree has both. The driver then replaces three methods at run time (`resolve_linked.py`).
- **Effect:** none on numbers. A paper cannot name one commit that makes its result.
- **Severity:** cosmetic. **Fix:** commit the patch on `feature/cleanup` and rebuild. *Pass:* the three R1-4 fits repeat to 1e-4 in kinchi2.

### F4. Small ones
- (R) `_mf_nnls.cpp:3185-3190`: `target_m` (99.99% of the mass) is computed but never used; the loop always takes up to 8000 orbits. The final answer is certified, so this costs time only.
- (R) The MGE surface densities are written with 2 decimals (0.07 for an outer remnant Gaussian). About 100 Msun; cosmetic.
- (R) The energy check accepts 1% drift of |E| from start to end, as upstream does.
- (R) The `_ridge_kl` penalty (6.7-9.8 in all real fits, V) is in neither chi2 nor kinchi2. It differs by about 1 between models; harmless, but should be stated.

## 3. Attacked and could not break

1. **Orbits, end to end (V, chkB, chkB3).** Own deprojection, potential (quadrature over ellipsoids), DOP853 at 1e-9, symmetry copies, projection and binning; 12 orbit bundles from 1.1" to 97".
   - Per ring, typical agreement is 0.001-0.004 in mass fraction and 0.1 km/s in dispersion. Difference of the 2D histograms 0.4-5%; with swapped axes 24-79%, mirrored 3-70%.
   - The three largest (2.0, 3.3 and 4.7%) are box-file bundles. For the last two, my own code at 1e-9 and at 1e-10 differs from itself by 2.7 and 4.6%: chaotic orbits near the black hole, not a bug. The first I did not repeat.
   - Deprojection: p 0.97537, q 0.44764, u 0.97538, mass 3.23949e6, identical to the Fortran log.
2. **Library to histogram (V, chkA).** Own reader of the raw files plus stored weights gives `hst_h.npy` to 4e-16. So mirrored tubes, box order, axis order and normalisation are right.
3. **Frame and symmetry (V).** HST mean tangential motion peaks at rotation 14 deg (aperture file: 14.3), right-handed; mirrored it falls from 6.2 to 0.65 km/s. Gaia: 13 deg. Tangential anisotropy has the right sign in both (radial minus tangential variance, data / model: HST 45 / 42, Gaia 7 / 11 km2/s2). MUSE and RVS rotation have the right sign (data-model correlation of the means 0.95 and 0.92).
4. **float32 (R).** The payload is an integer count / N with counts < 2^24, so the error is ~6e-8.
5. **Emergency path of the integrator (V).** 0 retries in all 988 logs (Grid v3 and all `a5_lib*`). No orbit was ever replaced by a copy.
6. **Certificates (V).** Uncertified weight files: 1 of 372 in Grid v3 (as doc 25 says), 0 of 122 in `a5_lib*`, 0 of 109 real refits, 0 of 95 noise-free refits.
7. **R1-4 (V).** Old and new solver, three fits: kinchi2 differs by at most 9e-6, chi2 by at most 3.4e-5. The claim holds.
8. **RVS velocity grid (V, chkH).** The library has 27 bins, the data 26, so RVS must be rebinned. Upstream's method would add 5% to the RVS variance; our spline version (`kinematics.py:16`) adds 0.00. **Keep it.** Simpler still: write the RVS set with 27 bins.
9. **Edge bins of 1D sets set to zero (V).** Raised in `gemini-B-code.md` point 1. For this model the edge bins hold at most 3e-5 of the mass; the full-covariance MUSE and RVS sums are unchanged (2248.48, 261.16). That point is closed for this model.
10. **Binaries (V).** The Fortran binary, orbit engine and Gram library have the same md5 in prod, lin and clean; the solver library differs only in lin, as intended.
11. **HST aperture centres (V).** Star-weighted and pixel centres differ by up to 46", but only far out; at R < 60" they are equal and no aperture changes side of 10" or 30".
12. **Seeds (R).** Each orbit has its own seed, so results do not depend on how the work is split. Tube and box runs use the same phases; harmless.

**A real correction to keep:** upstream does not rotate proper motions by psi, our Fortran and engine do (R). At psi = 90.1 deg it does not matter; it will once p is free.

## 4. Simplifications without loss

**Size (V, git diff --stat):** 241 files, +70,413 / -2,781. Doc 25 counts only `dynamite/` (+26,662).

**Not in doc 25's list, or only partly:**
- About 14,000 lines of agent plans in `docs/superpowers`: delete.
- `relative` proper motions, rotation rows and `vp_polish.py` (~1,200 lines): unused by the present configuration; user decision.
- The Dense76 mode and the scalar Fortran dprkn8 path. Keep upstream's DOP853 as the one slow reference.
- `sbh_probe.f90`, one-off `dev_tests`.
- **Disk (V):** 550 `.dens.npz` copies in `linked_refit*/resolve` take 971 GB. They belong to only 119 libraries and are rebuilt when missing. Keep one copy beside each library, or none. (I deleted nothing here.)

**Agreed with doc 25:** `orblib_f.f90` (2,709 lines, dead), `vera/`, adelie, the custom cvxopt solver, `wseqp`/`_qp_gram`, the laplace path, and last ADMM/Gram.
Order matters: `resolve_linked.py` still uses `_qp_gram` for the `wseqp` and `pois` modes. Drop those modes first.

**Smallest patch on top of upstream (R):**
1. `orblib_f_new_mirror.f90`, `fast_orblib_engine.cpp` and the potential it needs: orbits, psi rotation, compact output.
2. `start_grid.py`, and a compact reader in `orblib.py`.
3. `cdf_regrid_matrix`.
4. `_mf_nnls.cpp/.py` with per-aperture matrices, and **one hook** in `weight_solvers.py`: "give me rows and targets". This replaces laplace, relative, rotation and the run-time method replacement.
5. The light and ridge terms in use, and the hash of F2.

I estimate 8,000-10,000 lines instead of 70,000; not tried.

**Check that nothing changed, after each deletion:** (a) one library remade and compared bit by bit; (b) references A, B, C of doc 25: kinchi2 within 1e-4, all certified; (c) one `fullreal` fit (`a5_lib35:1`, kinchi2 288841.2) with D within 0.05.

## 5. Not checked

- The four proposed refits of F1. F1's effect on D is therefore open.
- Orbits in a potential without a black hole or with a flat core, and other viewing angles; only one library was integrated independently.
- Bar/disk code, LVM, BayesOpt generator, GP code, dark halo code: not used by these results.
- `_mf_nnls.cpp` was read in part only; I rely on its certificate and on the agreement with the older solver.
- A full solve on `feature/cleanup` with 2D data only; whether PSF 0 is right for each data set.
