# 10 — Speed-up audit: weight solving (NNLS / Gram / ADMM layer)

Auditor: Claude, 2026-12-16. Scope: the weight-solving changes between the legacy base and production.
- Legacy base: `fcecd2f^` = `6aa90a7`. VERIFIED: `git rev-parse fcecd2f^` and the node `$W/dynamite-6aa90a7` HEAD are both 6aa90a78.
- Production: `feature/turbo-round` `e7596e8`. VERIFIED: the node `$W/dynamite-turbo` is at e7596e8 with a clean `git status`. `dynamite/_fast_orblib.c` has the same md5 as the committed blob (019263f9…). `libfast_orblib.so` was built 0.6 s after the .c was written and exports exactly the 25 symbols the wrapper binds.

Files in scope:
- `dynamite/weight_solvers.py` (+181/−78);
- `dynamite/_fast_orblib.c` / `.py` (new);
- the PM-scatter and walker call sites in `dynamite/orblib.py`;
- `_init_weight_worker` in `dynamite/model_iterator.py`.

The pool commit `fcecd2f` does not touch `weight_solvers.py` (empty diff). Line numbers refer to e7596e8.

## 1. Summary verdict

**By code reading and synthetic tests, the NNLS problem solved in production is the legacy problem, and every change that production executes in this layer is exact or round-off only.** It has the same rows, the same econ weighting, the same intrinsic and projected mass constraints, the same ridge (0.03), and the same ADMM settings and termination test. I found no approximation and no bug on the production code paths.

**Pending:** confirmation on a real library with the production code (Test B1, finding F1), and a bound on ADMM convergence for the stored production weights (Test C, finding F2).

On the specific questions:

- **Rows, weighting, constraints, regularisation: identical.**
  - The three grid configs have identical `weight_solver_settings`. These are `config_split_r1_backup.yaml` (R1, legacy code), `config_pooled.yaml` (R2–R5) and `config_turbo_v3.yaml` (R6+). The only differences are three keys that the turbo config adds:
    - `gram_active_cols: true` (new key, default True);
    - `gram_syrk_dtype: float64` (new key, default float64);
    - `admm_precision: float64` (the legacy default is already float64, `weight_solvers.py` base:1576).
  - All three set the same values for `nnls_solver: admm`, `gram_blockwise`, `admm_alpha 1.9`, `admm_tol 1e-10`, `admm_free_p`, `ridge_lambda 0.03`, `nnls_dtype float32`, `lum_intr_rel_err`, `sb_proj_rel_err` and `GH_sys_err`. Measured with a yaml diff on node-10.
  - No hunk touches the construction of `con`/`econ`, the row set, the ridge, the column scaling or the chi2 evaluation.
- **ADMM or NNLS in production?** ADMM, in both legacy and production: `nnls_solver: admm` plus `gram_blockwise` normal equations.
- **Normal equations instead of a direct least-squares solve?** Not new. Legacy 6aa90a7 already forms G = AᵀA blockwise (`NormalEquationAccumulator`, dsyrk) and runs ADMM on the column-normalised Gram plus ridge. Whatever condition-number squaring exists is pre-existing and was not introduced by these commits.
- **float32 anywhere?**
  - Orbit-library values are stored as float32 in both codes (`nnls_dtype: float32`, legacy behaviour). The new C reader does the same single double→float rounding as the legacy downcast.
  - In production, every accumulation is float64: Gram, cross term, Cholesky and ADMM.
  - The float32 PM-scatter kernel (`scatter_pm_hist_f32_c`) is **not reached in production**. `velhist0` is always allocated float64 (`orblib.py:2823,2833`), so the f64 kernel is the one that runs.
  - The float32 Gram option (`gram_syrk_dtype: float32`) and the f32 ADMM option are off in production. Both produced NaN chi2 when Gemini tried them (finding F3).
- **Is "40-shell intrinsic dsyrk" a model change?** No. It feeds the same intrinsic rows to the accumulator in 40 contiguous row blocks, one per radial shell of `density_3D` (`weight_solvers.py:2333-2341`). The sum of block rank-k updates is AᵀA, so this is EXACT up to summation order. The model-changing `shell_plus_outer_polar` intrinsic set exists only on `feature/grid-v2-fixes` (7997ed5), which is not production.
- **Agreement with legacy, same library (measured here from Gemini's stored outputs):**
  - Two re-solves of the legacy R1 library `orblib_001_001` (ml 2.66) reproduce the R1 legacy weights to max|Δw| = 1.5e-14 and 7.5e-14. The relative error on every weight above 1e-6 is ≤ 3.3e-9 and ≤ 2.9e-8. Details in §3.
  - The in-process chi2 of the earlier of the two runs matched R1 to all four printed decimals.
  - **Both runs predate the last NNLS commit (ce29ca0).** That commit adds the C pack, the zero-alloc G_sub and `potrs_lower_f64`.
  - The production code's NNLS has been shown exact only on synthetic matrices (§3, Test A: ≤ 2e-15). It has not yet been run on a real library against legacy weights. Test B (§4) is the one decisive run still outstanding.

## 2. Hunk-by-hunk table (base 6aa90a7 → e7596e8)

| # | location (e7596e8) | change | class | evidence |
|---|---|---|---|---|
| 1 | weight_solvers.py:28-29 | import `ssyrk`, `_fast_orblib` | EXACT | import only. The .so is optional (`available()`), with fallback to the legacy path |
| 2 | weight_solvers.py:313-353 `_feed_kin_chunks` | Replaces three identical legacy kinematic chunk loops (old lines ~2268, ~2352, ~2446). New C path: tiled transpose, float32→float64, multiply by `1/econ`, and a row-nnz count into a C-order block. It is used only if the .so is loaded, src is C-contiguous f32/f64, `gram_active_cols`, and **no econ in the set is 0**. Otherwise the legacy `copyto` + `_econ_divide_block` path runs verbatim | ROUNDOFF (x·(1/e) vs x/e: ≤1 ulp per entry) | Test A: G vs numpy 2.5e-16, v vs legacy 1.6e-16, P 1.4e-15. The econ==0 guard keeps the legacy warning and zeroing behaviour (the C path is never used when it would apply) |
| 3 | weight_solvers.py:404-457 | accumulator ctor gains `active_cols`, `syrk_dtype`, and a reusable `_g_sub_buf` | EXACT | bookkeeping |
| 4 | weight_solvers.py:491-582 `add()` | Hybrid rank-k update. Zero rows skipped; rows with nnz ≤ `min(3500, max(256, n/12))` go to the Gustavson C kernel; dense rows go to dsyrk, either on the active columns (gather + dsyrk into G_sub + `scatter_add_upper`) or, if active columns ≥ 60 % of n, full dsyrk on the gathered dense rows. Thresholds only choose the path, not the result | ROUNDOFF (summation order) | Test A, all five block types incl. multi-block and buffer reuse: upper(G) vs numpy ≤ 2.0e-16, P vs legacy dsyrk ≤ 1.8e-15, q ≤ 5e-16 (normalised max error, §3) |
| 4a | weight_solvers.py:537, 566 | `dsyrk(..., c=G_sub, overwrite_c=1)` with the **return value discarded**. Correct only if scipy writes in place into the F-contiguous `np.empty` view | EXACT on this scipy, FRAGILE | Test A exercises this path and passes. If a scipy/f2py change ever made a copy, G_sub would hold uninitialised memory with no error (finding F4) |
| 4b | weight_solvers.py:526-532, 556-561 | float32 `ssyrk` Gram option | APPROXIMATION, **not used** (production `gram_syrk_dtype: float64`) | Gemini's `hyb_f32all_a16` gave chi2 = NaN on R1 (log `RESULT hyb_f32all_a16 … chi2=nan`) |
| 5 | weight_solvers.py:643 | drop `_g_sub_buf` before the mirror | EXACT | memory only |
| 6 | weight_solvers.py:1830-1838 | read `gram_active_cols` (default True) and `gram_syrk_dtype` (default float64, asserted f32/f64) | EXACT | config plumbing |
| 7 | weight_solvers.py:2303-2307 | pass the new settings to the accumulator | EXACT | |
| 8 | weight_solvers.py:2333-2341 | intrinsic rows fed per radial shell (`intrinsic_masses` = `density_3D` (norb, n_r, n_th, n_ph), C order, so the blocks are contiguous shells) | EXACT (same rows, same econ, same b; a partition of the sum) | `orb_int` is F-ordered, so each shell slice is non-contiguous. `count_row_nnz` returns None and the legacy dsyrk branch runs (Test A block 4: bit-identical to legacy, error 0) |
| 9 | weight_solvers.py:2427, 2499, 2581 | the three loops call #2 | as #2 | |
| 10 | weight_solvers.py:5424-5426 | ADMM `_msolve`: `potrs_lower_f64` (OpenMP blocked forward/back substitution) replaces `dpotrs` when p ≥ 2048 and f64 | ROUNDOFF | Reads only the lower triangle (safe with `dpotrf(clean=0)`). Test A, p = 2600: vs dpotrs ≤ 1.8e-15, residual ≤ 8.4e-15. Race-free by inspection (disjoint writes per thread) |
| 11 | _fast_orblib.c:103-134 `scatter_add_upper_*` | scatter G_sub upper triangle into G at sorted indices | EXACT (one add per entry) | parallel over columns, distinct targets |
| 12 | _fast_orblib.c:183-216, 586-612 | nnz counts / active-column detection | EXACT (integers) | |
| 13 | _fast_orblib.c:222-303, 480-546 | Gustavson CSR→CSC sparse AᵀA, upper triangle | ROUNDOFF | Relies on ascending column indices per row (`if (i > j) break`), which holds by construction. int32 column/row indices are fine at n = 45,000 and ≤ 8,192 rows/block |
| 14 | _fast_orblib.c:441-584 `pack_kin_block_and_nnz_*` | see #2 | ROUNDOFF | |
| 15 | _fast_orblib.c:614-688 gathers | copies, plus (f32 variants) a cast used only by #4b | EXACT / unused | |
| 16 | _fast_orblib.c:309-379 + orblib.py:2390-2411 `scatter_pm_hist_c` | C scatter of PM histograms into `velhist0[kin]` (float64), same index map as legacy (`row = ivmin0+centre0`, `col = ivmin1+centre1`, `ap = ap−idx_ap_reset[kin]−ap_off`), and `=` semantics as in legacy `orblib.py:2451` | EXACT (bit-identical) | Test A: `np.array_equal` with a reference scatter on a synthetic Fortran file. No bounds check in C (finding F5) |
| 17 | _fast_orblib.c:345-379 `scatter_pm_hist_f32_c` | float32 output variant | not reached in production | `velhist0` is always float64 |
| 18 | _fast_orblib.c:14-97, 691-850; orblib.py:1987-2003, 2139-2165, 2236-2372 | C record walkers (mmap and 16 MB `read()` streaming), `MADV_SEQUENTIAL`, in-RAM walk cache instead of `.walk.npz` when C is available | EXACT (index arithmetic only; madvise is a hint) | My checks: streamed walkers identical to the in-memory walkers on 40 MB PM and 24 MB LOSVD synthetic files, which cross 16 MB buffer edges (`walker_check_big.py`). In-memory PM walker equals the reference (Test A) |
| 18b | _fast_orblib.c:144-180, 856-928; orblib.py:2698-2713 `read_qgrid_density(_fd)_c` | C reader for orbtypes and density moment 0 from the decompressed qgrid file. This builds `density_3D`, which becomes `intrinsic_masses`, i.e. the intrinsic-mass rows. It is called on every library read (on the decompressed temporary, so for `.bz2` libraries too); `plain_exists` only controls the `.dens.npz` cache. Added in 5c684c2, after every same-library benchmark | EXACT (bit-identical) | Index map checked by reading the code: legacy `reshape(quad_light, sizes[::-1])[..., 0]` takes flat element `c·size_ql` for C-order cell c, which is what the C reader does. My check `qgrid_check.py` (synthetic Fortran qgrid file, size_ql = 16 and 1) gives `np.array_equal` vs the legacy `_read_individual_orbit` logic for both orbtypes and density |
| 19 | model_iterator.py:990-1006 `_init_weight_worker` | per-worker MKL/OpenMP thread limits (16 in production) | ROUNDOFF (thread count changes BLAS summation order) | performance only. Two OpenMP runtimes (libgomp for the .so, MKL's) share the process; no correctness effect found |

Not in this layer, but read because they affect what the solver sees. Owners of the other layers should confirm.
- `model.py` `_has()` (8d35eb6) counts an uncompressed `.dat` as "done", so a truncated `.dat` from a crash would pass the done-flag check.
- Deferred compression (`defer_orblib_compress`) compresses after the solve.
- `qgrid_light_only` changes which qgrid moments are stored. Intrinsic masses use moment 0 only; the C reader handles `size_ql=1` with a memcpy (`_fast_orblib.c:916-917`).

## 3. Error budgets and measurements

**Gram assembly (hunks 2, 4, 8, 13).**
- These change only summation order and replace one division by a multiplication with a reciprocal.
- Bound per entry: about (rows per entry)·eps·|G_ij| ≈ 455k × 1.1e-16 ≈ 5e-11 relative worst case. The typical value is √rows·eps ≈ 1e-13.
- Measured on synthetic blocks with lognormal(σ = 2 dex) values:
  - upper(G) vs float64 numpy: ≤ 2.5e-16 (max |Δ| / max |G|);
  - P vs the legacy dsyrk path: ≤ 1.8e-15;
  - q: ≤ 5e-16.
- The metric is normalised to the largest entry. Element-wise relative error on tiny entries can be larger, still at round-off level.

**Triangular solves (hunk 10).**
- 1.8e-15 relative vs dpotrs. ADMM is a contraction with tol 1e-10 on the primal and dual residuals, so a perturbation of order 1e-15 per iteration moves the fixed point by about 1e-15·κ_ADMM.
- This is far below the stopping tolerance: legacy rounds converge in 355–468 iterations, at about 1/10 of the 4,000 cap, with pri/dual residuals 2.5e-11 to 1.0e-10. Those are the 34 `status=optimal` lines in `dr4std/grid/dynamite20261212-154930112345.log`, all from legacy/pool rounds.

**Same-library weight agreement (Gemini outputs; numbers measured by me on node-10).** Reference: R1 legacy weights `dr4std/grid/NGC5139_output/models/orblib_001_001/ml02.66/orbit_weights.ecsv` (45,000 orbits, Σw = 1).

| run (dir under dr4std/inv/nnls_turbo_bench) | code state | max abs Δw | L1 Δw | max rel Δw (w > 1e-6) | support |
|---|---|---|---|---|---|
| hyb_exact_f64_a16 (Dec 12 ~17:50) | hybrid Gram v1 (≈ ab3d782) | 7.5e-14 | 2.8e-11 | 2.9e-8 | 12,968 = 12,968, symmetric difference 0 |
| v2_exact_f64_a19 (Dec 12 23:13) | working tree between 326c4a6 and ce29ca0 | 1.5e-14 | 3.9e-12 | 3.3e-9 | 12,968 = 12,968, symmetric difference 0 |
| v21_light_f64_n12 (Dec 13 00:14) | ≈ ce29ca0, but on a **re-integrated turbo library** (`input_directory` = `turbo_round_test/input`, turbo Fortran, `qgrid_light_only`) | 2.6e-3 | 0.27 | 242 | not a same-library test |

- The hyb_exact chi2 was printed in-process: `RESULT hyb_exact_f64_a16 … chi2=651955.4327 (diff=-0.0000) | kinchi2=610356.9285 (diff=+0.0000)` (`logs/`).
- The `all_models.ecsv` in v2_exact is a copy of hyb_exact's (identical mtime to the ns), so v2 has no independent chi2 record. Only its weights are independent.
- The v21 Δchi2 of +332 belongs to the orbit layer, not to NNLS. That run reproduces its own reference model m00 to +0.0000 (`logs/nnls_v21_light_n12.log`).

**TURBO_NOTES claim "Δχ² = +0.0013 on m06_legacy_rep1": UNVERIFIED.**
- I found no log or file containing it.
- `logs/m06_legacy_rep1.log` is a legacy (dynamite-pool) solve and reports chi2 766078.31 only.
- `logs/kkt_m06_*.log` evaluate the turbo Gram code on stored weights with a different chi2 decomposition: they report chi2_sum, not DYNAMITE chi2.

## 4. Tests prepared

Directory `$W/audit_turbo/weight_solving/`, with `W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat` and `PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python`.

**Test A, `test_a_unit.py` (synthetic, all new code paths). Already run single-threaded: every check PASSED, numbers in §2/§3.**
- It stubs the package `__init__`, because `dynamite.analysis` imports arviz and that alone took more than 150 s on node-10.
- The appended walker section timed out in the full run (the node was loaded). It passed separately in `walker_check.py` and `walker_check_big.py`.
- Still to run: the **multi-thread race check**. Small: 16 cores, under 1 GB, about 3 min.
  ```
  $W/launch.sh audit_ws_unit_t16 "cd $W/audit_turbo/weight_solving && OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 DYN_DIR=$W/dynamite-turbo AUD_TMP=$W/audit_turbo/weight_solving $PY -u test_a_unit.py"
  ```

**Test B, `test_b_same_library.py` (the decisive one).**
- What it does: solves ONE stored orbit library with a chosen code version, then compares against the grid's stored weights and `all_models` chi2. It writes `runs/<code>_<lib>/result.json` with max|Δw|, L1, relative Δw, the support difference, Δchi2/Δkinchi2 and the last ADMM status lines.
- Data safety:
  - Nothing under `dr4std/grid` is written. The `.bz2` files are symlinked into a scratch `datfil/`.
  - The legacy `.npz` walk/density caches are deliberately not linked, so each code reads the library through its own reader.
  - The script asserts that `dynamite.__file__` comes from the requested tree.
- Configs: turbo uses `config_turbo_v3.yaml`; legacy uses `config_split_r1_backup.yaml`.
- Footprint, per cell:
  - about 52 GiB peak RSS (hyb_exact profile; legacy assumed ≤ 80 GiB);
  - 16 cores;
  - 20–45 min for turbo, up to about 75 min for legacy (TURBO_NOTES legacy NNLS 74.5 min);
  - scratch disk: decompressed library temporaries, tens of GB, under `runs/`.
- B1 also exercises the C qgrid reader (row 18b) on a size_ql = 16 library.
- Run the cells one at a time or on different nodes, after the usual load/memory precheck.
- Not yet run end-to-end. Watch the first minutes of B1 for setup errors (Configuration/orblib API).
```
# B1 DECISIVE: production NNLS on the legacy R1 library vs the R1 legacy weights. Pass: max|dw| <~ 1e-12, |dchi2| < 0.01
$W/launch.sh audit_ws_turbo_r1  "cd $W/audit_turbo/weight_solving && PYTHONPATH=$W/dynamite-turbo  MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 $PY -u test_b_same_library.py --code turbo --lib r1"
# B2 replicate baseline: legacy NNLS re-run on the same library (run-to-run jitter of legacy itself)
$W/launch.sh audit_ws_legacy_r1 "cd $W/audit_turbo/weight_solving && PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 $PY -u test_b_same_library.py --code legacy --lib r1"
# B3 production determinism on a production (turbo) library: re-solve the best-kinchi2 turbo model vs its stored weights.
#    The ref chi2 includes chi2_ext_added (recorded in result.json); compare kinchi2 when it is non-zero.
$W/launch.sh audit_ws_turbo_best "cd $W/audit_turbo/weight_solving && PYTHONPATH=$W/dynamite-turbo MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 $PY -u test_b_same_library.py --code turbo --lib best"
# B4 optional: legacy NNLS on a turbo library (may fail on qgrid_light_only files; a failure is informative, not a finding)
$W/launch.sh audit_ws_legacy_best "cd $W/audit_turbo/weight_solving && PYTHONPATH=$W/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 $PY -u test_b_same_library.py --code legacy --lib best"
```

**Test C, `test_c_kkt.py` (closes F2 without logs).**
- For stored production weights it evaluates the objective gradient with the production code (`rhs_only` accumulator, so no p×p Gram is built). It reports `_kkt_gap_bounds` `gap_sc`, an upper bound in objective (chi2) units on the stored solution's distance from the exact optimum.
- Logic is Gemini's `fix_interp/check_kkt.py`, reviewed. The library is read through a scratch datfil, and only the JSON is kept.
- Pass criterion: gap_sc ≪ 1 (Gemini's own kkt logs on m06 show 1.6e-10 to 6.8e-9).
- Footprint: no Gram, so dominated by reading the library. Estimated ≤ 60 GiB (not measured), 16 cores, about 10–20 min per model. Eight models take about 2–3 h sequentially.
```
$W/launch.sh audit_ws_kkt "cd $W/audit_turbo/weight_solving && PYTHONPATH=$W/dynamite-turbo MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 $PY -u test_c_kkt.py top5 rand3"
```

**Small checks already run (single core, node-10):**
- `walker_check.py` and `walker_check_big.py`: PASS.
- `qgrid_check.py`: PASS.

## 5. Findings, ranked by severity

1. **F1 (MEDIUM, process): the production NNLS code (ce29ca0) has never been compared with legacy on a real library.**
   - The only real-library exact matches (§3) predate ce29ca0, whose C pack, zero-alloc G_sub and OMP potrs were committed at 00:54 on Dec 13. The node's `weight_solvers.py` mtime is 00:42 on Dec 13.
   - The run12 comparison (Δkin −112 ± 638) mixes orbit-integration and NNLS changes, so it cannot isolate this layer.
   - The same applies to the C qgrid reader (5c684c2, Dec 13 12:57), which is only covered by a synthetic file.
   - Synthetic tests show the new code is exact to round-off, so I expect B1 to pass. Until it does, "NNLS bit-for-bit with legacy" is a claim. Run B1.
2. **F2 (MEDIUM, observability): ADMM convergence of the 132 production models is unrecorded.**
   - The production driver is `run_dr4grid_inference.sh`, which runs `active_gp_inference.py` (line 50, verified; not `_v2`). That file (lines 827 and 1230; 827 is in the child process that runs `PooledModelIterator`) calls `logging.disable(logging.WARNING)`. That suppresses the INFO "ADMM QP: status=…" lines and also the WARNING "ADMM QP did NOT converge… last iterate, not a verified optimum" (`weight_solvers.py:4845-4852`).
   - A non-converged solve would enter `all_models` silently. Solver exceptions give NaN weights, which are visible as NaN chi2.
   - I found no turbo-round DYNAMITE log on the node.
   - Legacy rounds converged comfortably (355–468 of 4,000 iterations), so non-convergence is unlikely but unverified.
   - Fix: raise the disable level to ERROR, or record `solver.status` and iterations in the weights file (which grid-v2-fixes 7997ed5 does).
   - Test C bounds the effect after the fact for selected models. B3 records the status for one model.
3. **F3 (LOW, latent): both float32 options produce NaN chi2 on the real library.**
   - The options are `gram_syrk_dtype: float32` and `admm_precision: float32` (`hyb_f32all_a16`, `hyb_f32admm_a16`: `chi2=nan`).
   - They are not used in production, but nothing guards against enabling them. Recommend refusing them or deleting the f32 paths (`weight_solvers.py:526-532, 556-561`; `_fast_orblib.c:120-134, 345-379, 630-644, 674-688`).
4. **F4 (LOW, fragile): the dsyrk return value is discarded** (`weight_solvers.py:530, 537, 566`).
   - Correctness depends on scipy/f2py writing in place into `G_sub`, an `np.empty` view. It holds today (Test A passes).
   - A silent copy would inject uninitialised memory into G. Assign the result, or assert `np.shares_memory`.
5. **F5 (LOW): C kernels do no bounds checks.**
   - `scatter_pm_hist_c` writes `out[(r0+i0)*stride + col*na + a_loc]` with indices taken from the file. Legacy numpy would raise IndexError on a malformed or truncated record (or wrap on negatives); C writes out of bounds.
   - This needs an inconsistent orbit file; the walkers do check record framing.
6. **F6 (INFO): `TURBO_NOTES.md` overclaims for this layer.**
   - "verified bit-exact" and "Δχ² = +0.0013 / KKT gap ≤ 5.7e-8" have no traceable artefact.
   - The `logs/kkt_m06_*.log` gap bounds (1.6e-10 to 6.8e-9) evaluate weights of the m06 replicas; kkt_m06_rep1 apparently uses the legacy-pool-solved m06_legacy_rep1 weights. I found no job script for these runs.
   - None of these logs is a legacy-vs-turbo comparison.
   - "Zero-physics-compromise" is true for this layer as far as the code goes, but not for the release as a whole (orbit layer).

## 6. What I could not establish

- Whether ce29ca0+ reproduces legacy weights on a real library (F1; B1 decides).
- Whether every one of the 132 production solves reached `status=optimal` (F2).
- Multi-thread behaviour of the C kernels under real contention. Race-freedom was shown by inspection only; Test A at 16 threads is prepared but not run.
- Exact compiler flags of the deployed `libfast_orblib.so`. TURBO_NOTES states `-O3 -march=native -fopenmp`, without `-ffast-math`. `#pragma omp simd reduction` reorders sums, which is round-off only. I did not inspect the binary for `-ffast-math`.
- Whether `model.directory` and the Configuration API behave in 6aa90a7 exactly as the B script assumes. The script follows Gemini's `run_turbo_nnls.py` pattern, which ran on the turbo code; the legacy cells are untested.
- Effects outside this layer that feed the solver: orbit integration, the qgrid-light reader, deferred compression and the done-flag. Those belong to the other audit sections.
