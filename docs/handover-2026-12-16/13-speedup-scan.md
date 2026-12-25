# 13 — Algorithmic speed-up scan: DYNAMITE production pipeline (and veldist)

Auditor: Claude (subagent), 2026-12-16 / 17 UTC. Read-only on all repositories. On astro-node-13 I made small single-core measurements; the write footprint is listed in §8.
Code: `pjs902/dynamite feature/turbo-round` = **e7596e8** (production). Paths are given as `git -C /Users/pesmith/research/dynamite show feature/turbo-round:<path>` with e7596e8 line numbers.
Labels:
- **MEASURED** = I measured it here.
- **LOG** = read from production logs or profiles.
- **CLAIM** = Gemini's number, not reproduced.
- **EST** = arithmetic estimate.

Exactness classes:
- **EXACT**: bit-identical, or round-off only from summation order.
- **EXACT-KKT**: the same unique optimum, certified by a KKT gap.
- **APPROX**: a quantified approximation that needs an error budget against realisation noise (sigma_seed ~ 3.0k kinchi2, 07-priorities B3).
- **MODEL**: a model change.

## 0. Bottom line

- **Where the time goes (per production model, about 12.8 CPU-h in total):**
  - orbit integration, about 8.7 CPU-h (about 65–70%);
  - the NNLS weight solve, 9–22 min wall at 16 threads.
- **Integration split.** Integration is about 65% force evaluations and 35% sampling/histogramming (a derived split, §1.2). Box orbits are 63% of the integration time.
- **The largest NNLS item is the ADMM finish.** ADMM runs to 1e-10 when a one-shot active-set "polish" would certify the same optimum. Production ADMM is 146–224 s; under the grid-v2 / A/B regularisers it is 1,500–1,700 s per solve and **still unconverged**.
- **Two smaller exact NNLS items**, worth about 30–100 s each on a plain-file library:
  - a single-threaded strided copy (MEASURED 35 s per solve on one quiet core);
  - re-reading the proper-motion files for every aperture group.
- **On bz2 libraries (every stored library, i.e. all re-solves), decompression to GPFS is 6–11 min per solve** (LOG). That, plus the Gram rebuild, is what Gram caching (R4) and a RAM / zstd decompress (R12) remove.
- **The only big integration lever is the integrator (DPRKN8).** It is an approximation whose budget is still pending.
- **Nothing is reusable across grid models exactly.** Every free parameter changes the potential, and M/L reuse is parked. The one large exact reuse is **within a library across solver settings**, i.e. caching the Gram matrix by block. That is what the coming regularisation and κ campaigns need.

## 1. Measured cost model (production, iterations 7–16)

### 1.1 Per-iteration and per-model wall time (LOG: `NGC5139_output/pool_timings_iter*.json`, 12 models per iteration, 64 cores)

| iter | wall h | chunk wall-sum per model, median [range] h | NNLS wall median [range] s | merge median s | integration wall median s |
|---|---|---|---|---|---|
| 7 | 3.25 | 11.23 [9.25–12.85] | 914 [803–1427] | 62 | 7148 |
| 8 | 3.34 | 11.80 [7.99–12.58] | 1347 [703–2059] | 177 | 7773 |
| 9 | 2.44 | 9.23 [8.30–10.06] | 853 [565–1116] | 59 | 4957 |
| 10 | 2.81 | 9.16 [7.48–10.37] | 924 [571–2333] | 63 | 6435 |
| 11 | 2.54 | 9.53 [7.88–11.04] | 814 [623–1078] | 54 | 5240 |
| 12 | 2.41 | 8.78 [8.47–9.28] | 779 [553–952] | 44 | 5017 |
| 13 | 2.69 | 8.93 [7.68–9.73] | 847 [724–1072] | 58 | 5513 |
| 14 | 3.32 | 12.67 [8.15–13.40] | 1026 [653–1971] | 111 | 8191 |
| 15 | 2.47 | 8.75 [8.10–9.26] | 849 [648–1203] | 55 | 4734 |
| 16 | 2.59 | 9.32 [8.23–10.86] | 933 [767–1266] | 49 | 5093 |

Notes on reading this table:
- The chunk wall-sum grows with node load: iteration 14 has a median of 12.7 h, against 8.8 h in iteration 12, on the shared node (load about 170/192 today). The Fortran CPU time below is the better per-model figure.
- Iteration 6 has no complete timing record.
- IC generation takes about 55–61 s per iteration.
- The iteration ends with a single NNLS tail of about 1,000 s. In iteration 16 the last integration ended at 8,121 s, its NNLS at 9,172 s, and the iteration at 9,340 s. During that tail at most 3×16 threads are busy.

### 1.2 Integration (LOG + EST: `models/orblib_012_002/datfil/orblib{,box}.log`, the best model)

| family | CPU s (sum of "Time spent one orbit") | DOP853 nfcn | retries | per-dither time |
|---|---|---|---|---|
| tube | 11,654 (3.24 h) | 3.26e10 | 1,241 | 28.8 ms |
| box | 19,509 (5.42 h) | 7.44e10 | 13,755 | 48.2 ms |

- The per-energy-shell time is roughly flat for tubes (345–477 s per shell). For boxes it peaks mid-grid at 0.9–1.05 ks per shell. The IMBH shells are not the expensive ones.
- **Derived split (EST).** Both families store the same 50,000 samples per dither (×8 mirrors, ×5 kinematic sets plus qgrid). Solving t = a·nfcn + b·50,000 on the two families gives:
  - a ≈ 0.19 µs per force evaluation;
  - b ≈ 0.27 µs per stored sample.

  So force evaluations are about 65% of integration CPU (tube 52%, box 72%) and sampling/histogramming about 35%. This agrees with Gemini's post-DPRKN8 eu-stack profile (33% histogram store, 26% ip_accel, after 2.6× fewer force evaluations).
- **Integration settings** (production config: `orbital_periods 200`, `sampling 50000`, `dithering 3`, `accuracy 1e-5`):
  - force-evaluation cost scales with the number of periods;
  - histogram cost scales with `sampling`;
  - each orbit is a bundle of 27 dithers; 45,000 orbits = 15,000 box + 2×15,000 tube (mirrored).

### 1.3 NNLS internals

LOG: `DYNAMITE_GRAM_PROFILE` JSONs on the node, 16-thread runs on real 45,000-orbit libraries.

| profile | total Gram s | hst_pm dsyrk | hst_pm read_group (11×) | intrinsic dsyrk | finalize | **outside any phase** |
|---|---|---|---|---|---|---|
| fix_interp/m06_replica | 450 | 187 | 58 | 76 | 23 | **50** |
| turbo_validation_plots/v21 | 1,225 | 156 | **632** | 62 | 20 | **193** |
| turbo-v4-proto t1a_gomp16_sp4000 | 895 | 224 | 87 | 39 | 24 | **369** |
| turbo-v4-proto v3_baseline_gomp1 | 1,048 | – | – | – | – | **143** |
| nnls_turbo_bench/hyb_exact_f64_a16 | 1,829 | – | – | – | – | **178** |

- **Per-group read times** (`set1/read_group{g0}`): group 0 dominates. It holds the lazy decompression or first read: 582 s (v21, a bz2 library), 17–28 s (plain or cached). Groups 1–10 take 3–16 s each, so the repeated passes cost 29–138 s per solve in total, not the whole read_group column.
- **"Outside any phase"** is not decompression (`hold_decompressed` decompresses lazily, inside the first read phase). The strided reshape copy of R1 is one identified part: MEASURED 0.31 s per 0.63 GB group-slice on one core, × 10 × 11 ≈ 35 s per solve on a quiet core. The rest of the 50–369 s is unattributed. The large values come from Gemini's contended 16-thread benches.
- **ADMM, production ridge 0.03:**
  - 224 s, 463 iterations, B1 on the R1 library;
  - 146–158 s in the Tier-1A bench;
  - one Cholesky factorisation (fixed rho), then about 0.38 s per iteration, which is two triangular solves on the 45k factor and memory-bandwidth-bound.
- **ADMM under the A/B / grid-v2 regularisers** (LOG `logs/ab_gram_b00_r2.log`): 1,516–1,708 s per variant, **status unknown at 4,000 iterations**. Assembly from the component cache takes only 75–99 s. Supports are 4,100–5,600 orbits.
- **B1's 25 min is not representative of production.**
  - It read a legacy library: bz2 plus a 16-moment qgrid, so read and Gram took about 21 min.
  - Production NNLS reads plain `.dat` files through the deferred-compression symlink and does no decompression.
- **Shape of the problem** (from the profile notes plus my walk of the production files):
  - p = 45,000 columns;
  - about 455k rows, of which hst_pm has 1,406 apertures × about 272 cells, about 382k rows (84%);
  - gaia_pm has 69 apertures × 729 cells;
  - intrinsic rows: 16,000 (40×20×20).

### 1.4 Structure measurements (MEASURED; single core on node-13, C walker of the production `.so` on `orblib_006_000` plain files, about 5 s per file)

- **Proper-motion occupancy:**
  - (orbit, hst aperture) pairs non-zero: tube 33.9%, box 36.4%;
  - orbits per hst aperture: median 4,849 of 15,000 tube orbits;
  - a non-zero record holds on average 82 native cells (median 66, max 675);
  - mean native cells per (orbit, aperture): tube 27.2, box 47.0.

  So the hst rows are only a few per cent dense, but dense at aperture level: active-orbit fraction about 0.35 per aperture and 0.43 per 30-aperture (8,192-row) chunk.
- **Model dsyrk flop count against chunking** (rows × active² / 2, tube counted twice):

  | apertures per chunk | relative flops |
  |---|---|
  | 1 | 0.61 |
  | 4 | 0.74 |
  | 8 | 0.82 |
  | 30 (current) | 1.00 |
  | 128 | 1.32 |

  Aperture-level blocking can cut flops by at most 1.6×, at much smaller k. That is not worth it (§3, R11).
- **Support overlap between grid models** (orbit_weights.ecsv; 20 random models from iteration ≥ 7):
  - support size median 14,770 (13,106–15,722);
  - the nearest earlier model in normalised parameter space covers only **69%** (62–72%) of a model's support, or 91% of its mass;
  - the union of the 5 nearest earlier models has 25.1k orbits (56% of p) and covers 95% (93–97%).

  The top-12 models alone give the same picture: the best model covers 63–66% of each of the others.
- **Compression** (one core, 50 MB slices from the middle of production files):

  | file | lbzip2 compress | zstd-3 compress | bz2 size | zstd-3 size |
  |---|---|---|---|---|
  | box pm | 22.6 MB/s | 180 MB/s | 3.32 MB | 6.16 MB |
  | tube pm | 32 MB/s | 270 MB/s | 3.63 MB | 6.46 MB |
  | qgrid | 44 MB/s | 420 MB/s | 2.26 MB | 2.52 MB |
  | losvd | 12 MB/s | 110 MB/s | 11.2 MB | 14.5 MB |

  - zstd-19 on box pm gives 3.75 MB (+13% against bz2); I did not time its compression.
  - Decompression on box pm: lbzip2 -d 45 MB/s per core; zstd 390–480 MB/s.
  - Serial `bzip2` on the first 200 MB of the box pm file ran at only 2.5 MB/s, but production uses `lbzip2 -n 8` (ENV_mkl/bin, found by `_bzip2_cmd`).
  - EST production compression cost ≈ 700 CPU-s per model (≈ 1.5% of model CPU), all off the critical path (deferred).

## 2. Ranked opportunities

The R numbers are labels; the final order is in §5. "Test" is the minimal check that would prove the change safe.

### R1. Remove the uncounted strided copy in the split PM path — EXACT
- **Where:** `git -C /Users/pesmith/research/dynamite show feature/turbo-round:dynamite/weight_solvers.py`:2426, `src = orb_kins.reshape(n_orbs, -1)` in the read-side aperture-group loop of `construct_gram_and_rhs_blockwise`.
  - `orb_kins` comes from `git -C /Users/pesmith/research/dynamite show feature/turbo-round:dynamite/kinematics.py`:2408 `return np.moveaxis(rebinned_vd, 3, 1)`. With no rebinning (the B1 log prints "No rebinning necessary"), that is a **non-contiguous view**.
  - The reshape is therefore a full single-threaded strided copy of each group: about 45,000 × 128 × 272 × 4 B ≈ 6.3 GB, × 11 groups.
  - No profiler phase wraps it: `prepare_group` totals 0.0–0.1 s.
  - The C pack in `_feed_kin_chunks` (:313) is used only on C-contiguous input, so it sees the copy, not the view.
- **Current cost:** MEASURED ≈ 35 s per solve on a quiet core (the same reshape on a (4500, 16, 17, 128) float32 array, × 10 × 11). Under contention it is part of the 50–369 s "outside any phase" (LOG). Gemini's Tier-1A gives 43.95 s → 1.22 s on a 5.58 GB block (CLAIM, `experiments/fitstat/turbo_v4/v4_patches/pack_strided_pm_tiled.c`).
- **Change:** pack straight from the strided 4D view in C. Either land Gemini's staged tiled packer, or give `pack_kin_block_and_nnz_*` explicit strides. No layout change elsewhere.
- **Expected gain:** about 35–100 s wall per solve (4–12% of the NNLS); about 11 GiB less peak RSS (CLAIM).
- **Risk:** low. The values are bytes copied identically.
- **Test:** on one production library, build G with and without the change and compare the SHA-256 of upper(G) and of v (same thread count). Plus Test A from 10-turbo-audit-weight-solving with a strided input.

### R2. Read each PM file once per solve, not once per aperture group — EXACT
- **Where:**
  - the loop `for g0 in range(0, n_ap, gap)` at `weight_solvers.py`:2387–2440 calls `orblib.read_vel_histograms(..., ap_group=(g0, g1))`;
  - each call memmaps the whole file again: `git -C /Users/pesmith/research/dynamite show feature/turbo-round:dynamite/orblib.py`:2319 `buf = np.memmap(fname, ...)` with `MADV_SEQUENTIAL`;
  - the record walk is cached (`_held_walks`), but the bytes are not.
  - Every orbit stores its 1,475 aperture records contiguously, so a 128-aperture group touches every orbit of the 14.2 GB (tube 5.4 GB + box 8.8 GB).
- **Current cost:** groups 1–10 = **29–138 s** per solve (LOG, per-group profile, §1.3). Group 0 (17–28 s plain, 582 s with bz2 decompression) is paid once either way.
- **Change, pick one:**
  - (a) **No code:** raise `gram_aperture_group` (128 → 352 or 704, i.e. 4 or 2 passes). This changes only the summation order. Group buffers grow about 3–6×; check peak RSS with 3 concurrent solves.
  - (b) **About 10 lines:** inside `hold_decompressed`, read each PM file once into an anonymous buffer (`np.fromfile`, 14.2 GB) and pass that buffer to `scatter_pm_hist` instead of a fresh memmap.
- **Expected gain:** about 25–130 s wall per solve. Production-node contention is unmeasured; the production solves have no profile.
- **Risk:** memory only. (b) adds 14.2 GB per concurrent solve against a 50 GB peak.
- **Test:** (b) SHA-256 of upper(G) and v identical. (a) max|ΔG|/max|G| ≤ 1e-13, then B1-style max|Δw| ≤ 1e-12 and |Δchi2| < 0.01.

### R3. ADMM finished by active-set polishing (plus optional adaptive rho) — EXACT-KKT
- **Where:** `git -C /Users/pesmith/research/dynamite show feature/turbo-round:dynamite/weight_solvers.py` `AdmmNonNegSolver` (:5215–5510; fixed rho, one `dpotrf` at :5408, `_msolve` :5420) and the admm branch of `solve()` (:4790–4860).
- **Building blocks that already exist:** `_kkt_gap_bounds` (:740), the ADMM `z_exit`/`u_exit`, and the working-set loop `_lap_working_set` (:2878).
- **Current cost:**
  - production ridge: 146–224 s, 463 iterations to tol 1e-10;
  - A/B / grid-v2 regularisers: **1,516–1,708 s, unconverged at 4,000** (LOG);
  - 11-regularisation records that b01's KL variant converged in 2,940 iterations while b00's did not converge in 4,000, so "better conditioning" alone does not reliably fix it.
- **Change** (OSQP's solution polishing, Stellato et al. 2020): every K iterations (e.g. 25–50):
  1. take S = {z > τ};
  2. solve the equality-constrained QP on S directly (Cholesky of P_SS + ridge, with |S| ≈ 4–16k, so 0.02–1.4e12 flop, seconds; the total-mass row via its Schur complement; one or two steps of iterative refinement against the full P);
  3. drop any w_S ≤ 0 and repeat;
  4. accept when every j ∉ S has gradient γ_j ≥ 0, i.e. when `_kkt_gap_bounds` gap ≤ tol.

  Production runs `admm_free_p: true`, so P's buffer **becomes** the Cholesky factor C. The full gradient therefore uses the identity `gram_quadratic_form` relies on (:5513): P x = C(Cᵀx) − ρx, i.e. two triangular matvecs (about 16 GB of memory traffic, under 1 s). P_SS comes from the strict upper triangle that `dpotrf(lower=1, clean=0)` should leave untouched, plus the known diagonal (1 + ridge). Failing that, form it from C's S rows (about |S|²·p flops).

  P + ridge is positive definite, so the optimum is unique and a passing KKT check certifies that it *is* the optimum. The result is more accurate than ADMM at 1e-10.
  - Optional: residual-balancing adaptive rho. Refactorisation costs about 30–60 s at p = 45k, so cap the number of rho changes; it becomes cheap once polishing works on S.
- **Expected gain:**
  - production: about 100–170 s per solve (ADMM to support identification + about 5 s);
  - grid-v2 / A/B regime: from 25–28 min unconverged to converged in minutes.
  - EST; **the unknown is how many iterations ADMM needs before the support stabilises.** The test measures it.
- **Risk:** low for correctness (the certificate is checked). Two caveats:
  - With an effectively zero ridge (uniform_w μ = 1e5), P_SS may be ill-conditioned; that is what the refinement step is for.
  - "The upper triangle survives dpotrf" must be verified once with a unit test against an un-factored copy.
- **Test:**
  - (i) B1 library (R1, ml 2.66): polished weights vs stored legacy weights, max|Δw| ≤ 1e-12, identical support (12,968), |Δchi2| < 0.01; log the polish iteration.
  - (ii) ab_gram b00 control: KKT gap_sc ≤ 1e-6 where ADMM reported "unknown".
  - (iii) Test C models: gap_sc unchanged or smaller.

### R4. Gram block cache for re-solve campaigns on a fixed library — EXACT
- **Where:** the same accumulator (`NormalEquationAccumulator`, :372) fed per block in `construct_gram_and_rhs_blockwise`. `experiments/fitstat/node_workspace/dr4std/ab_proto/ab_gram_study.py` `build_component_cache` already does this outside DYNAMITE (assembly 75–99 s per variant, LOG).
- **Why it is exact:**
  - G = G_kin + G_prj + G_int;
  - the kinematic rows (econ = data errors) do not change when the regulariser, ridge or mass-row formulation changes;
  - a uniform change of `lum_intr_rel_err` scales G_int by exactly 1/κ², **except** for intrinsic cells on the `error[error <= 0] = 1.0e-16` floor in `construct_gram_and_rhs_blockwise`. Those rows do not scale and must be kept in a block of their own; their number per library is not counted here.
- **Current cost:** each re-solve pays the whole read + Gram, 400–1,830 s (§1.3). Wave 2/3 (12-launch-plan) re-solves stored libraries many times: audit_reg, κ calibration (6 models × 46 min), Test C, rerun_top.
- **Change:**
  1. accumulate G_kin (+ G_prj) once per library: upper triangle, float64, 8 GB per library on scratch, or keep it in memory across a sweep;
  2. per variant, add the variant's mass and regulariser rows (intrinsic rows rebuilt in 39–76 s, or a scalar rescale), normalise, and solve (with R3).
- **Expected gain:** 7–30 min saved per extra variant per library.
- **Risk:** storage (8 GB per cached library, only for the libraries being swept); the cache must be keyed on the library md5 plus the kinematic econ settings.
- **Test:** for one library, compare the cached-sum P with a fresh build (max relative difference ≤ 1e-13), and the weights after the solve (max|Δw| ≤ 1e-12).

### R5. DPRKN8 integrator (8th-order FSAL Runge–Kutta–Nyström, Ω = 0 only) — APPROX
- **Where:** `git -C /Users/pesmith/research/dynamite show feature/turbo-round:legacy_fortran/orblib_f_new_mirror.f90` `real_integrator` (DOP853 call at :614–:640) and the staged `experiments/fitstat/turbo_v4/v4_patches/dprkn_integrators.f90`.
- **Current cost:** force evaluations are about 65% of integration CPU (§1.2), at 1.07e11 evaluations per model.
- **Gemini's measurements (CLAIM, `turbo_v4/results/e2e_dprkn8_summary.json`, 45k orbits, **dithering = 1**):**
  - nfcn 2.60× fewer;
  - CPU 1.70×, boxes 1.86×;
  - retries 14,638 → 0;
  - Δkinchi2 = +265, against one seed pair of 474 at dithering = 1.
- **Expected gain:** EST, consistent with my split: integration 8.7 → about 5.2 CPU-h per model, **about −30% of total model CPU**, and the integration wall falls by about the same factor.
- **Symplectic integrators:** not pursued. Fixed-step symplectic (leapfrog / Yoshida) schemes need a time transformation (Poincaré / KS-type regularisation) to step through the IMBH sphere efficiently on eccentric box orbits, and they would still need dense output for the 50,000 samples. That is more machinery for a gain that DPRKN8 already captures in nfcn.
- **Risk:** not bit-exact (chaotic orbits decorrelate at any perturbation; ml ×(1+1e-6) moves kinchi2 by 3.5–4k). The budget so far comes from one pair at the wrong dithering. It also needs the Ω ≠ 0 → DOP853 fall-back.
- **Test (existing harnesses):**
  - (i) the phase-locked T1 (`audit_turbo/orbit_potential`) with DPRKN8 as the "code" arm: tube shells code/phase ≲ 1 and coherent-bias ratio ≲ 1;
  - (ii) a T3-style seed test at **production dithering 3**: ≥ 3 seeds × {DOP853, DPRKN8} on orblib_012_002 and m06. Pass if |mean Δkinchi2| < 2·σ_seed/√n with σ_seed ≈ 3.0k, and the kinchi2 rank of the 2 models is preserved.

### R6. Sampling and orbital-period knobs — APPROX (numerical resolution); measure, do not change yet
- **Where:** `orblib_settings.sampling` (50,000) and `orbital_periods` (200), via `XEND = integrator_n_orbits*tcirc(orbit)` at `orblib_f_new_mirror.f90`:614.
- **Cost (EST, §1.2):**
  - sampling is about 35% of integration, so 50k → 25k saves about 17%;
  - periods are about 65%, so 200 → 100 saves about 32%.
- **Risk:** finite-time averages of chaotic box orbits are probably what sets σ_seed. Shorter runs may *raise* the noise that already blurs the ranking (B3). Conversely, longer runs might buy noise reduction.
- **Test:** T3-style σ_seed at {100, 200} periods and {25k, 50k} samples (3 seeds each, one model). Adopt only if σ_seed and the mean are unchanged within errors.

### R7. Exact Fortran micro-wins — EXACT, small
- **qgrid_store:** `hunt` at `orblib_f_new_mirror.f90`:2835–2837 and :2892–2894. CLAIM 6.7% of integration after DPRKN8, so about 3–4% today. Inline the search, or compute the index directly from the uniform log grid with an edge check.
- **Copies:** `pos(:,:) = pos_t(:,:)` and the copies to pos_old/vel_old/vel (:676–679). Four 1.2 MB copies per dither, about 1–2% (EST).
- **Test:** `audit_turbo/pipeline` rng_chunk_test style SHA-256 of all four streams with psf = 0, before and after.

### R8. Barrier-free batch scheduling — EXACT, structural
- At the end of each iteration, one NNLS tail of about 1,000 s runs with ≤ 48 threads busy on a 64-core allocation (§1.1). That idles about 3–8% of the node.
- Fix: start the next BO proposal as soon as one model finishes (asynchronous qLogNEI), or overlap the next batch's IC/integration with the NNLS tail.
- R1–R3 shrink the tail anyway. Low priority.
- **Risk:** it changes the BO loop, not the numbers; asynchronous proposals interact with the trust-region logic.
- **Test:** replay one iteration's proposals with the asynchronous scheduler; per-model results must be bit-identical to the barrier run.

### R9. Certified working set built before the library read — EXACT-KKT; not now
- Build G only over S (`_gram_cols` support in the accumulator, as in `_lap_working_set`), then certify with a full-gradient pass over the library and add violators.
- Measured support overlap (§1.4): S would need to be about 25k orbits (union of 5 neighbours, 95% coverage). That gives dsyrk + ADMM about (0.56)² ≈ 0.31×, but it costs one extra library pass plus at least one violator round.
- Net perhaps 1.5–2× on the Gram, with much more moving parts than R1–R3. Revisit after R1–R3 if the Gram still dominates.
- **Risk:** extra read pass and rounds; a stale S costs a full second Gram.
- **Test:** as R3 (i), plus a log of the number of rounds and violators per model over one iteration.

### R10. Mixed-precision Gram (ssyrk) with float64 refinement — APPROX; rejected for now
- Both float32 options gave NaN chi2 on the R1 library (weight-solving F3).
- A safe version needs a float64 residual pass over the library (an extra read) and iterative refinement in the solve.
- At best it gains about 2× on the dense dsyrk part (156–224 s). Not simple; do not pursue.

### R11. Exploiting more sparsity in the Gram — EXACT; low value
- **Aperture blocking:** at most 1.6× fewer flops at k = 272 (§1.4). Lower BLAS efficiency and more scatter traffic probably cancel it.
- **Cell-level sparsity** (rows a few per cent dense) is already used by the hybrid Gustavson path (`_fast_orblib.c` `sparse_ata_upper_rows_f64_c`, threshold about 3,500 nnz per row). Typical hst row nnz is EST 2.5–3.6k, i.e. at the threshold. Benchmarking MKL `mkl_sparse_syrkd` on one hst group is the only untried variant.
- **Tube mirror symmetry:** for mirrored tube pairs G[t′,s′] = G[t,s] exactly, about 11% of the entries. It needs velocity grids symmetric about the flip axis; fiddly. Not recommended.
- **Risk:** new C paths with thread/order effects.
- **Test (if ever tried):** Test A plus SHA-256 / ≤1e-13 on upper(G).

### R12. I/O format — EXACT; about 0 on the grid's critical path
- Production NNLS reads plain `.dat` and compression is deferred, so bz2 → zstd or a column-sparse format saves nothing per grid model.
- **Re-solves:** measured CPU rates put a full-library decompress (18.6 GB) at about 410 CPU-s with lbzip2 against about 45 s with zstd. The *observed* decompress-plus-first-read in re-solves is far larger:
  - 582 s in v21's group 0, plus 79 s for set0;
  - about 10 min for the losvd + qgrid pairs in B1 (legacy library).

  The decompressed temporaries (about 14 GB) are written to GPFS and read back. The cheapest fix is to decompress to node-local `/dev/shm` (RAM) or a pipe instead of the datfil: EXACT, a few lines in `_decompress` (`git -C /Users/pesmith/research/dynamite show feature/turbo-round:dynamite/orblib.py` around :1880–1915). Gain: about 5–10 min per re-solve; test: identical bytes (SHA-256 of the temporary) and identical G.
- zstd-3 output is 1.8–1.9× larger on pm data; zstd-19 is +13% (compression speed untimed). R4 avoids the read altogether for sweeps.
- **float32 storage of the pm/losvd histogram payloads:** the files hold float64, the solver downcasts to float32 on read. Storing float32 halves pm I/O and disk, and is bit-identical *for the NNLS*. The qgrid must stay float64, because the intrinsic rows use float64. It touches the Fortran writer and every C walker (hard-coded 8-byte stride). Low.
- **Skip the merge** (44–177 s, 18 GB copy per model): readers could consume the chunk files directly. Low.

### R13. Reuse across grid models — mostly impossible exactly
- **M/L library reuse:** PARKED for paper 1 (user, 12-09). Flag only. Velocity rescaling is exact only if *every* mass component scales with M/L. Here M_BH and the sBH Gaussians are free in M☉, so it would be an approximation.
- **Every other free parameter** (q, p, u, M_BH, sBH mscale/rscale) changes the potential, so the orbits must be re-integrated. Distance is fixed.
- **What is identical** (data, apertures, rebin maps, econ of the kinematic rows) already costs seconds.
- **Warm-starting ADMM from a neighbour:** rejected. Support overlap is 69% (§1.4), (z, u) do not transfer between different P, and R3 makes it moot.
- **Risk/test:** none needed (nothing proposed). If M/L reuse is un-parked, the test is the T3 seed-SD comparison of reused against freshly integrated libraries at 2–3 M/L offsets.

### R14. Analytic potential instead of the spline — rejected
- The full force call costs about 0.19 µs (EST from §1.2).
- The exact MGE force (`tp_accel`) needs a 1D quadrature over 25 Gaussians per call, i.e. hundreds of exponentials; EST ≥ 5× slower. **Not measured**: `audit_turbo/orbit_potential/probe_force` could time it in seconds.
- Plummer BH and DM are already analytic (`bh_and_dm_accel`).
- Other spline variants Gemini tried (float32 table, fast log, SIMD gathers: 0.97×, 0.91×, 0.61×) were slower.
- **Test, to close the estimate:** time 10⁶ calls of `tp_accel` against `ip_accel` with `probe_force` (single core, seconds).

### R15. Model-level levers (MODEL) — flag only
- **Dithering:** tier3a found that dithering = 1 gives kinchi2 about **44k higher** (worse) than dithering 3 on average (6 models; linear-fit residual RMS 14k, ρ = 0.94). Not a substitute.
- **Orbit count and placement** (07-priorities C: logrmin −0.5 puts about 47% of orbits inside 18″): the NNLS scales as p² (Gram) and p³ (Cholesky), integration as p. This is a grid-v2 design decision, entangled with the IMBH science.
- **Intrinsic-mass row formulation** (Fix 1B: 40 shell rows): changes the model (11-regularisation). It also removes most of the 16,000 intrinsic rows (39–76 s of dsyrk).

## 3. veldist (secondary; nothing measured)

- `fit_all_bins` (src/veldist/veldist.py:1209) fits bins sequentially. Each `KinematicSolver.run` builds a new NUTS program, because M's row count N_stars differs per bin, and then calls `jax.clear_caches()` (:873).
- **EXACT option:** pad M to a few row-count buckets, with masked rows contributing exactly 0 to the log-likelihood and gradient (mask the log term; do not use zero rows, which would give log 0). Compile once per bucket. The gain depends on the compile/sample ratio, which I did not measure.
- Bins are independent, so they can run in separate processes. Chains are already parallel via host devices.
- The design-matrix build is O(N·K) erf differences and negligible. No change suggested.

## 4. What the NNLS would look like after R1–R3 (EST)

| state | NNLS wall |
|---|---|
| today, quiet node (m06_replica-like) | Gram 450 + ADMM 150–220 ≈ 650 s |
| today, production median | 850 s |
| after R1 + R2 | Gram ≈ 60–230 s less |
| after R1 + R2 + R3 | ADMM ≈ 50–100 s, NNLS ≈ 450–600 s |

- On the production grid that is about −25 to −40% of the NNLS, with the end-of-iteration tail shrinking with it.
- What remains is the dense hst_pm dsyrk (156–224 s), the intrinsic dsyrk (39–76 s) and the Cholesky. These are irreducible without R9/R10-type changes.
- In grid-v2 / A/B and re-solve work, R3 + R4 + the R12 decompress fix change minutes-to-hours into minutes.
- Integration remains about 70% of CPU. Only R5 (and the R6 knobs, if they pass their noise test) move it materially.

## 5. Top 5 recommendations

Order: expected gain on the work actually coming (grid-v2 solves, Wave 2/3 re-solves, next grid), with exact items preferred at similar gain. R numbers are labels from §2.

| # | change | where | measured current cost | expected gain | class | risk | minimal proof |
|---|---|---|---|---|---|---|---|
| 1 | ADMM finished by active-set polishing with a KKT certificate; optional adaptive rho (R3) | weight_solvers.py AdmmNonNegSolver :5215, solve() :4790; reuse `_kkt_gap_bounds` :740 | production 146–224 s (463 iterations); A/B / grid-v2 1,516–1,708 s **unconverged at 4,000** | production −100 to −170 s per solve; v2 regime converged in minutes (iterations to support identification unmeasured) | EXACT-KKT | low (certificate checked); verify P_SS recovery after in-place dpotrf | B1 library: abs(Δw) ≤ 1e-12, same 12,968 support, abs(Δchi2) < 0.01; ab_gram b00 ctrl: gap_sc ≤ 1e-6 |
| 2 | DPRKN8 integrator, Ω = 0 only (R5) | orblib_f_new_mirror.f90:614; turbo_v4/v4_patches/dprkn_integrators.f90 | integration 8.66 CPU-h per model (best model), about 65% in force evaluations | about −40% integration CPU, about −30% per model (CLAIM 2.6× nfcn, 1.7× CPU at dithering 1) | APPROX, budget pending | medium: validated on one seed pair at dithering = 1 only | T1 phase-locked ratios ≲ 1; ≥ 3 seeds × 2 integrators at dithering 3 on 012_002 and m06: abs(mean Δkin) < 2σ_seed/√n, rank preserved |
| 3 | For re-solve campaigns: cache G_kin (+G_prj) per library (R4) and decompress bz2 to RAM, not GPFS (R12) | NormalEquationAccumulator :372 (ab_gram_study pattern); orblib.py `_decompress` around :1880–1915 | per re-solve: decompress + first read 6–11 min (LOG v21, B1), Gram 400–1,830 s | −5 to −10 min (decompress) and −7 to −30 min (Gram) per extra variant per library | EXACT (keep floored intrinsic rows as their own block) | storage 8 GB per cached library; cache key = library md5 + kinematic econ | cached-sum P vs fresh build ≤ 1e-13, weights ≤ 1e-12; SHA-256 of decompressed bytes identical |
| 4 | Pack PM groups straight from the strided moveaxis view (R1) | weight_solvers.py:2426 / kinematics.py:2408 | MEASURED 35 s per solve on a quiet core; part of 50–369 s unaccounted in benches | −35 to −100 s per solve | EXACT | low | SHA-256 of upper(G), v identical on one library |
| 5 | Read each PM file once per solve, or raise `gram_aperture_group` to 352–704 (R2) | orblib.py:2319; weight_solvers.py:2387 loop | groups 1–10 = 29–138 s per solve (LOG) | −25 to −130 s per solve | EXACT | memory (+14 GB per concurrent solve, or larger group buffers) | SHA-256 of upper(G) identical (single read); abs(Δw) ≤ 1e-12 (bigger groups) |

## 6. What I did not check

- **R1/R2 fixes were not run.**
  - R1 is the isolated reshape timing on a synthetic array of the production shape (35 s per solve, quiet core) plus code reading.
  - R2 comes from the per-group profile phases.
  - What makes up the rest of the 50–369 s "outside any phase" in the contended benches is unattributed.
  - None of the 132 production solves has a profile, so contention effects on R1/R2 in production are unknown.
- **R12/R4:** the decompress cost comes from two bench libraries (v21, B1 legacy), not from a timed production re-solve.
- **R3:** the number of ADMM iterations to support identification is unmeasured, so the gain is a range, not a measurement.
- **The integration force/sample split** is a two-point fit on one model's logs (assumes the same per-sample cost for tube and box). No profiler run.
- **DPRKN8** numbers are all Gemini's. I neither reran them nor read `dprkn_integrators.f90` in detail.
- **Production NNLS logs** do not record phase timings or ADMM status (logging disabled to WARNING, F2). The NNLS breakdown comes from bench profiles on real libraries, not from the 132 production solves.
- **Not timed:** zstd-19 compression speed; `tp_accel` vs `ip_accel`; MKL `mkl_sparse_syrkd`; veldist compile vs sample time.
- **Interpolation-grid build time** per model is not measured. Chunks wait on it, but other models' chunks fill the cores.

## 7. How measured (§1.4 and the support / log statistics)

All runs were single core on astro-node-13 with `ENV_mkl/bin/python`, each under 3 min, reading production files only.
- **PM structure:** `_fast_orblib.walk_pm_records_file` (production `.so`) on `models/orblib_006_000/datfil/orblib{,box}_pm_hist.dat` (n_ap_file = 1,475 = 1,406 hst + 69 gaia, confirmed by the walk ending at EOF). Occupancy from `nv > 0`. Chunk flop model = rows × active² / 2, with 272 rows per aperture and tube counted twice.
- **Support overlap:** `all_models.ecsv` plus each model's `orbit_weights.ecsv`; parameters min–max normalised (log M_BH, log sBH scales); seed 0 for the random draw.
- **Compression:** `dd` 50 MB slices into `/dev/shm`; lbzip2 / zstd from ENV_mkl/bin, `-n 1` / `-T1`; bash `time` user seconds.
- **Integration:** sums of "Time spent one orbit" and `DOP853_STATS` in `orblib_012_002/datfil/orblib{,box}.log`.

## 8. Node write footprint (all removed)

- One stray `scp` of a scan script to `$W/audit_turbo/pmwalk_scan_tmp.py`, deleted unused about 20 s later. Later scripts went through stdin.
- Temporary 50–200 MB slices and compressed copies in `/dev/shm/pes_scan*`, deleted in the same command.
- An accidental `python -` with empty stdin (no-op).
- No jobs, tmux sessions or kills.
