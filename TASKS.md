# Tasks

Detailed implementation plans for everything below: **`PLAN.md`**.
Suggested execution order is the table at the end of that file.

## `dynamite-turbo` v3 acceleration & forensic audit (2026-12-13) — `$W/dynamite-turbo` (`feature/turbo-round`, HEAD `8d35eb6`)
- **Principled fixes implemented (commits `5c684c2`, `8d35eb6`; 21/21 unit tests passing):**
  1. **Potential grid v3 (`interpolpotent.f90`, `dmpotent.f90`, `orblib_chunks.py`):** Fixed the double `conversion_factor` domain bug; separated exact analytic Plummer BH ($a=0.01''$) + exact analytic DM halo (`bh_and_dm_accel`) so the 3D grid stores only smooth cored triaxial MGE `tp_accel`; upgraded to branchless $C^2$ uniform tricubic B-spline (`320×56×32` SoA, `14.6 MB`, magic `315`, exact even-symmetry ghost-cell BCs, atomic write, self-verifying pure-MGE harmonic core `core_err ~ 3.7e-8`, 7-bin stratified `ip_testaccuracy`). Measured max relative force error across `3e-4″..5e3″` (`32,000` pts): `m00 (q=0.535)` **`3.01e-7`** vs Legacy `640×64×64` `1.70e-4` (**565×** better); `m10 (q=0.205)` **`3.97e-7`** vs Legacy `3.56e-4` (**896×** better).
  2. **GPFS streaming I/O (`_fast_orblib.c`, `_fast_orblib.py`, `orblib.py`):** Replaced ineffective cold `mmap(MADV_SEQUENTIAL)` (`36.3 s` vs `34.7 s`) with 16 MB sequential `read()` C streaming (`walk_pm_records_fd_c`, `walk_losvd_records_fd_c`, `read_qgrid_density_fd_c`), verified bit-exact (`0.00e+00`) against `mmap`. Cut exact-`float64` NNLS wall time from `74.5 min` (Legacy) / `56.1 min` (v2.1 4-way cold mmap stall) to **`8.92 min` solo** (`6.68 min` Gram incl. `50.6 s` real GPFS I/O, `50.1 GiB` peak RSS; **8.4×**), **`15.34 min` 3-way mean** in `run12_v3_clean` (**4.9×**), and **`14.14 min`** on Legacy `.bz2` archives.
  3. **Exact `PooledModelIterator` telemetry & uncompressed done-flag fix (`model_iterator.py`, `model.py`):** Writes real per-model `pool_timings_iter{N}.json`; fixed `AllModels` wiping `*_done` flags when `keep_uncompressed_orblib: true`.
- **Clean 12-model end-to-end verification (`run12_v3_clean` on `astro-node-12`, 64 cores, production `$W/dr4std/grid/input/NGC5139_dr4grid_xeast/` with LVM `PSF=[1.0]`, `ncpus_weights=3×16`, `defer_orblib_compress=True`, `keep_uncompressed_orblib=False`):**
  - **12/12 `all_done=True`, `chi2_ext_added=0.0`, production-identical `.bz2` archives (`20 GB` total for 12 models, `raw_dat=0`).**
  - **Total measured wall time:** **`144.48 min = 2.41 h`** (`8,669 s`; `8,745 s` incl. startup) — **`5.69×`** measured incremental speedup over `dr4grid R2` (64c Pooled Legacy, `13.7 h`) and **`15.3×`** over `dr4grid R1` (48/24c Split Legacy, `36.9 h`).
  - **Integration:** `95.55 CPU-h` total (**mean `7.96 CPU-h/model`**, `6.72–8.97 h`, `~3×–5×` pure CPU speedup vs Legacy), **`0 / 0` failed orbits** across all 540,000 bundles (`14.58M` dither trajectories; down from `408` on buggy v2), **`37.9×` fewer DOP853 retries** (`184,910` vs `7,008,937`, driven primarily by `dither_rtol` inheritance [`~16.5×` on `m06` ablation] + analytic BH + $C^2$ force).
  - **Scientific equivalence vs production `dr4grid` (all 12/12 models, incl. `m06 q=0.238` and `m10 q=0.205`):**
    - `kinchi2` Spearman rank correlation = **`1.000000`**; `d_kin` mean **`−112.4 ± 610.9`** (`[−1,063.9, +1,032.7]`); `d_mass` mean **`−95.2 ± 600.5`** (`[−862.0, +1,021.5]`); `d_tot` mean **`−207.6 ± 1,038.4`** — **zero systematic bias**, strictly inside the unmodified Legacy realisation jitter (`m06_legacy_rep1`: `d_kin = −1,302.3`).
    - Orbit structure: `max |Δw_box| = 0.0034` (`0.34%`); 30-shell weight `L1 = 0.0024–0.0055` across all 12 models.
  - **Exactness cross-checks:** Direct `dynamite-turbo` NNLS on `m06_legacy_rep1`'s Legacy `.bz2` library matched unmodified `dynamite-pool` NNLS to **`Δχ² = +0.0013` (`1.7e-9`), `Δkinchi2 = −0.0014`** (`14.14 min` vs `57 min`). Exact KKT certificates across 5 V3 solves verified global optimality to **`gap_sc = 1.6e-10 – 5.7e-8`, `gap_lin = 0.0`**.
- **Important DR4 finding (for Paper 1 / Paper 2 awareness, untouched in Paper 1):** In `dr4grid` (`ridge_lambda = 0.03`), `1,920` 3D intrinsic-mass cells on `m06` have `eim < 1e-12` (down to `8.55e-15`), generating `~37,000` of the `~40,000` $\chi^2$ ridge penalty and causing `~4.5%` of stellar mass to sit on orbits whose `col_j^2` jumps `>10×`–`1.6e5×` across random sampling phases (`m06_seed_only`, bit-identical `2.65e9` DOP853 calls: `Δχ² = +2,890`; `m00_replica`: `−3,315`; `m06_legacy_rep1`: `−1,229`).
- **Validation suite & plots:** `experiments/fitstat/speed/plot_turbo_validation.py` → 6 refreshed honest figures (`experiments/fitstat/figs/turbo_validation/index.html`) backed by `experiments/fitstat/speed/validation_data/run12_v3_summary.json` and `prof_{v3,leg}_m{00,10}.txt`. Live production `dr4grid` on `astro-node-11` untouched throughout.
- **2026-12-13 4-Stream Deliverables:**
  1. `dr4grid` turbo v3 handoff ready (untouched live R5 on node-11: 41/52 done, R5 integrating): `$W/dr4std/grid/config_turbo_v3.yaml` (dry-validated) + `switch_to_turbo_v3.sh`.
  2. Vectorized `pocoMC` (`pocomc 1.2.6` + `zuko 1.6.0` in isolated `$W/pocomc_pkgs`): `experiments/fitstat/speed/dynamite_pocomc.py` (deployed `$W/dr4std/pocomc/`). Surrogate `pocoMC` on live 41 `dr4grid` models completed in `63.5 s` (GP independently inferred `noise sigma = 880.1`, confirming our DR4 jitter diagnosis); `DynamiteVectorizedLikelihood` (`vectorize=True` → `PooledModelIterator`) verified 100%.
  3. HST mean-PM covariance audit: `docs/hst-covariance-audit.md` — exact rank-5 global covariance (`Tr = 46–582` globally, `≤ 1.3` inside $R<30''$ IMBH region), plus `< 2 MB` / `< 0.1%`-overhead Woodbury Schur-complement Gram downdate blueprint for DYNAMITE.
  4. `dynamite-turbo` release cleanup (`feature/turbo-round`, HEAD `e7596e8`): built `sbh_probe`, passed `32/32` unit tests (`12` skipped, `0` failed across 16 test files), cleaned `.gitignore`, added `TURBO_NOTES.md`.
- **2026-12-13 Optimal 4-Phase Active-GP + Surrogate `pocoMC` Inference Pipeline (`experiments/fitstat/inference/`, deployed `$W/dr4std/inference/`):**
  - **Direct `pocoMC` ruled out quantitatively** on our exact 7D ω Cen surface: even starved (`n_eff=128, n_act=64, no_ev`) takes `2,484` valid models (`20.7 d` @ 64c / `11.6 d` @ 128c); standard 7D (`512/256, ev=1k`) takes `16,830` valid models (`140 d` @ 64c / `78 d` @ 128c), and injected `σ=880` jitter adds `+20%` rejections and collapses under-tempered chains.
  - **LOO-CV GP warp discovery on live 41 `dr4grid` models:** `log1p(Δχ² / 2000)` Matérn-5/2 ARD GP cut basin (`Δχ² < 10k`) median LOO error **3.05×** (`5,985` vs `18,286` linear GP, using all 41 models with zero trimming; `LOO z_g sd = 0.98`).
  - **Built & deployed:** `active_gp_inference.py` (4-phase resumable engine: Phase 1 Sobol/LCB basin discovery → Phase 2 Kriging-Believer 15-pt Gauss-Hermite BAPE contour refinement with CPU-affinity restore guard & `EscapeFeasibility` auto-detection → Phase 3 high-res surrogate `pocoMC` + 128-draw joint GP epistemic marginalization + $y_{\min}$-invariant `logZ_abs` → Phase 4 24-model stratified out-of-sample verification & direct IS ESS), `plot_inference_diagnostics.py` (3 figures: `corner_7d.png`, `convergence_history.png`, `gp_calibration.png`), `run_dr4grid_inference.sh`.
  - **End-to-end validation:**
    - *Real `dr4grid` dry-run (`N=41`, read-only, `EscapeFeasibility` hard mode):* `LOO z_g sd = 0.98`, proposed 12 diverse `1σ–2σ` contour models (`pred Δχ² = 2,200–6,930`).
    - *Full 4-phase 7D curved-banana synthetic truth (`σ = 880` noise, `0 → 168` models = `~1.4 d` @ 64c / `~19 h` @ 128c):* Recovered all 7 parameters vs exact noiseless ground-truth `pocoMC` to **`|bias| ≤ 0.10σ`** (`−0.07σ` to `+0.10σ`), **`width_ratio = 1.01–1.07`**, **`epi/stat = 0.03–0.05`**, **`logZ_abs = −5.91 ± 0.02(stat) ± 0.05(epi)`** vs truth **`−5.89 ± 0.02`**, and **Phase 4 out-of-sample direct IS `ESS = 21.1/24 (88.1%)`**, `med|e| = 784`, `z_g = +0.12 ± 0.84`. Visually verified plots in `experiments/fitstat/figs/inference_validation/{synth_val,dr4grid_dryrun}/`.

## fitstat row accuracy / solver diagnosis (2026-12-08 night) — details: docs/row-accuracy-diagnostics.md (M1-M9)
- Diagnosed (no fixes to rows): flat rows h^2-biased, Delta F bias -680/-940 outer HST at fixed weights (width
  mechanism, not M/L); sharpened rows ~20-40x better but uncertified (needs h/2 library: Fortran orblib re-run ~18 h,
  45/33/41 bins, reuse begin.dat — AWAITING USER OK); negative sharpened rows = tail stars >= 3 sigma.
- Solver: stiffness = 16000 intrinsic rows (|A_r| to 1e14). User decision: treat them as exact equalities.
  New direct_exact.barrier_eq / solve_eq / Problem(eq_tag=) / CLI --eq (deployed as proto/direct_exact_eq.py; the
  production proto/direct_exact.py is untouched). Constraint-preconditioned PCG + residual update: toy suite certified
  to 1e-8 (eq_toy.py); on 005 PCG converges (~40 its/step).
- BUG found: barrier_newton's centring test lam2/2 < tol is not scale-free (needs lam2/mu); its n*mu certificates were
  not valid. Fixed only in barrier_eq so far.
- BLOCKER (open): from the soft L-BFGS optimum the equalities need a correction moving 4-9 T of mass (M8);
  intrinsic chi^2 there is ~36700 (~1.5 sigma/row). Feasibility of C w = d, w >= 0 being tested (LP simplex, LP IPM,
  NNLS; diag/eq_005.log, eqfeas_*_005.log). If infeasible: equalities are not an option as is -> user decision.
- Equalities change the statistic (intrinsic chi^2 leaves F): all F / Delta F must be recomputed the same way.
- mm10/mm32 stopped 2026-12-07 (ran on the replaced barrier).
- 2026-12-08 paper-1 route (fresh-eyes reviews: work/route_review_{sonnet,agy}.txt): A' = exact per-star likelihood via the
  production re-expansion loop at ridge 0. 005/008: Delta F(008-005) 13697.1 (passes) vs 13691.6 (direct L-BFGS), per-model F
  52-58 above direct, passes not strictly monotone. Running: r0m10/r0m32 (second pair, all unsharpened, ridge 0, reexpand 4);
  hf45b (h/1.96 HST library for 005, fine pack check 1e-6 vs production; then orbit-identity + fixed-weight row comparison);
  stretch_r0_s1 (A' stretch identity point; scripts work/stretch_r0_*_job.sh); all 5 other Upsilon points (2.66/2.76/2.86 node-13,
  3.065/3.165 node-11) and hf45_008 (node-13) also launched 09:03-09:45. ADMM QP at ridge 0 does NOT converge (tol 1e-10,
  4000 it) on the first solve of every job so far (as for t2_005/008) -- likely the source of the 52-58 per-model F excess;
  judge A' on Delta F vs direct, not on absolute F.
  2026-12-08 14:58: stretch r0_s1/ml3.065/ml3.165 done (exact.npz). Compare (ML0=2.92575) vs r0_s1, Laplace:
  3.065 (Y 3.024) hst +1625 gaia +439 veldist +47 lvm -134 total +1977; 3.165 (Y 3.123) +4093 +1158 +103 -228 = +5125.
  Exact (no p<=0 floor): 3.065 +827/+313/+34 = +1174; 3.165 +2373/+840/+77 = +3290 -> Laplace vs exact differ by
  ~800 (3.065) / ~1700 (3.165) in HST, >> ~175 library scatter -> per the doc rule, check the floor convention before
  adopting. Low-Y points (2.66/2.76/2.86, node-13) finishing. Solves take ~2 h each (r0m10 2nd solve done 12:28) and pass_files.py
  writes w_r0_p* only after all passes -> r0m10/32 results ~19-21:00, stretch points later.
  2026-12-08 15:11 FULL 6-point stretch (vs r0_s1): Laplace total 2.66 +1430, 2.76 -335, 2.86 -814, 3.065 +1977, 3.165 +5125
  (hst +578/-595/-780/+1625/+4093, lvm +716/+425/+190/-134/-228). Exact no-floor 2.66 +5269, 2.76 +1747, 2.86 +160, 3.065 +1174,
  3.165 +3290 (#p<=0 HST changes by +-1 only). Quadratic in s: Laplace s_min 0.9800 (Ups 2.810), residuals <=18 (smooth);
  exact s_min 0.9945 (Ups 2.894), residuals up to 190 (~library scatter). Same curvature (1/sqrt(c2) ~0.0007 in s).
  CORRECTION: exact total omits LVM, Laplace total includes it. Like-for-like (LVM added to exact, same diag term): exact
  Ups_min 2.906 vs Laplace 2.810; without LVM in either: exact 2.894 vs Laplace 2.792. Gap ~0.1 in Ups (~25x formal)
  -> Laplace-vs-exact discrepancy is real and shifts the M/L; resolve before adopting.
  15:28 per-aperture split (ml_stretch_stardiff.py r0_ml* vs r0_s1 -> $W/stretch/diag/sd_*.npz, diag/sd_analyse{,2}.py):
  HST gap (exact - Laplace, apertures with |gap|<50, i.e. without single p<=0 star switches worth ~1300 each):
  2.66 +4157, 2.86 +1037, 3.165 -1677 = the compare-script numbers. DIFFUSE: median per-aperture gap +2.5/+0.6/-0.85 over
  1406 apertures, not a few stars or apertures; roughly linear in (s-1) (~-55k*(s-1)) -> a slope error of the Laplace
  statistic in s, which moves the minimum. Per star the exact change is a near-cancellation (2.86: edge 4-8 cells +11.4k,
  edge >8 cells -11.4k). Hypothesis: third-order Taylor remainder about the data expansion point h0; with a baseline
  model-data misfit m0 the remainder difference is ~3 m0^2 k (s-1), i.e. linear. Next test: same apertures, quadratic in
  log h (or a cubic term) vs exact at h_s, h_g.
  15:36 RESULT (work/pt_test2.py -> $W/stretch/diag/pt2_*.txt): same Laplace data product (Lt, g, h0), quadratic taken in
  w = h^p instead of h, at the solve's h, apertures with p<=0 stars skipped. HST gap (exact - quad) p=1/0.667/0.5/0.4/0.333:
  2.66 +4238/+2932/+1273/-738/-3078; 3.165 -1792/-1060/-365/+455/+1413. Zero crossing is s-INDEPENDENT per set: HST ~0.44-0.46,
  veldist(MUSE) ~0.45, Gaia ~0.6. log h blows up (near-empty cells). Ups_min: exact 2.906, quad-in-h 2.806, quad-in-sqrt(h) 2.888
  (bias 0.10 -> 0.018). => the veldist product is salvageable for M/L if the quadratic is taken in a power of h (p per set,
  calibratable by whoever builds the product from the stars). Caveats: scored at A' (re-expanded) weights, not at weights from
  a pure h0-Laplace fit; h^p quadratic is not a QP in orbit weights (use for scoring, or as a reweighted/re-expanded QP).
  15:39 LAUNCHED caveat-1 check: stretch_r0nx_{s1,ml2.66,ml2.76} node-11, {ml2.86,ml3.065,ml3.165} node-13 = r0 packs with
  pm_laplace_reexpand 0 (single pass about data h0 = pure veldist route), then exact.npz (jobs work/stretch_r0nx_*_job.sh,
  setup $W/stretch/diag/stretch_r0nx_setup.sh; first two launches failed in setup, running since 15:52 as tmux windows
  stretch_r0nx3_*). When done: ml_stretch_compare over r0nx_*, and diag/pt_test2.py r0nx_X r0nx_s1
  -> does quad-in-h^p (p~0.45 HST/MUSE, 0.6 Gaia) still recover exact's Ups at weights from the h0-Laplace fit?
  18:07 RESULT (all 6 r0nx done; compare + pt_test2 -> $W/stretch/diag/pt2_r0nx_*.txt): at pure-veldist (single-pass h0-Laplace)
  weights, Ups_min: exact(+LVM) 2.919, Laplace 2.803, quad-in-sqrt(h) 2.894, quad-in-h^p with p = 0.44/0.60/0.45
  (HST/Gaia/MUSE, values fixed from the A' test, not refitted) 2.920. Zero crossings again s-stable and the same as A':
  HST 0.43-0.45, Gaia 0.60-0.61, MUSE 0.47. => SALVAGE WORKS for scoring: veldist product (Lt, g, h0) + per-set power p
  reproduces the exact M/L to 0.001; formal sigma ~0.004. Open: principled p (derive from per-aperture skewness/cell
  sharpness, or ship p with the product), fit-in-h^p (iterated QP) vs score-only, check on a second library.
  16:14 r0m10 DONE (w_r0_p1..p5, exit 0). Exact eval (direct_exact eval cache_m10_ml288 us): pass1 F 18458096.8, pass5
  18457513.1 (-584); KKT not tight (rms_on 710). NOTE: no direct reference dx_m10_ml288_c.npz exists (mm10/mm32 stopped
  2026-12-07 before solving) -> the pair gives A' Delta F(m10-m32) only; a direct comparison needs a new direct_exact solve.
  r0m32 still in its passes (ADMM non-converging warnings, as expected).
  18:10 r0m32 DONE; exact eval: pass1 18471491.5, pass5 18471037.7 (-454). Delta F(m32 - m10) = +13524.6 at pass 5
  (+13394.7 at pass 1; the re-expansion moves the pair difference by 130). No direct reference for this pair.
  2026-12-09 hf45b/hf45_008 DONE (h/1.96 HST libraries, same orbits: intrinsic rows identical, Gaia identical). At the coarse
  optima dx_00{5,8}_c, HST Delta F(005-008) over all stars: flat coarse +9.1, flat fine +345.7 -> h^2-Richardson
  flat ~+465; sharpened FINE +453.1. Per star (diag_fine.py, docs M10): PRODUCTION sharpened rows'
  Delta bias +0.7 inside 30", +80 outside (truth spread ~50); flat -461 (M4's -754 was its own h/2h truth being off by +290).
  2026-12-09 step 1 running: production regrid_one solves on the fine libraries (hf45solve_005 node-12, hf45solve_008 node-13;
  compare result.npz with noise/orblib_007_00X_seed4243*/result.npz). Fine library read is slow (>2 h).
  2026-12-09 step 3c DONE (docs/ml-reuse-investigation.md "Second library"): on library 008 the fixed powers p = 0.44/0.60/0.45
  give Ups_min 2.855 vs exact 2.858 (Laplace 2.738); on 005 2.917 vs 2.919. Open: principled p (3a), score-only vs fit (3b).
  Step 2: no change for paper 1 (production Laplace never hits p<=0); the exact-solver fallback rule stays a user call.
  2026-12-09 IMBH pair (pt3_imbh_005_008.txt): Delta(005-008) exact +7.5, Laplace -773, quad-in-h^p -34.5 (unsharpened rows).
  => the production Laplace score biases the IMBH comparison by ~-780; h^p scoring fixes M/L and IMBH Delta.
  Sharpened rows (docs "Sharpened rows"): IMBH Delta exact +490, Laplace -301, h^p(0.44) +326, h^p(HST 0.40) +457; M/L ray
  (orblib_001_001) Laplace 2.839, exact-hybrid 2.957, h^p(0.44) 2.929, (0.40) 2.945 -> recalibrate HST p for sharpened rows
  (~0.40 or below). experiments/fitstat/hp_rescore.py = score-only rescorer (p defaults still the unsharpened values).
- [ ] 2026-12-09 PAPER-CANDIDATE GRID READINESS (all-new Gaia DR4: PM, RVS, MGE; standard veldist histograms, DYNAMITE diag chi2).
  Have: DR4 MGE (numdens/mge/products/mge_direct_refit.ecsv, 12-04; node dr4mge/input, q range 0.20-0.75); DR4 PM hist
  (K=27, 69 bins, r>=300", 12-03, in dr4mge/input); DR4 RVS hist (24 bins, LOCAL only: omegaCen/dynamite_dataprep/NGC5139_input/
  gaia_dr4_rvs_veldist_xeast, 12-02; file names collide with MUSE veldist_*); HST/MUSE/LVM unchanged (11-17 packs).
  Decisions needed: PM error scaling (12-02 per-origin vs astro_crowding REPORT), PM grid K (27 vs 15-17), membership
  thresholds (PM P>0.9, RVS P>0.5), RVS-MUSE offset -5.87 km/s on 7 pairs (unexplained), keep escape-feasibility prior,
  ml range (DR4 MGE light +3.7%), n_max_mods. omegaCen/gaia_dr4/PLAN.md still says per-star exact for DR4 (superseded).
  Prep without decisions: assemble DR4 pack (RVS under gaia_rvs_* prefix), config from gprun/config_stage3 minus
  statistic/pm_laplace_* keys, dynamite_frame.py --check, one smoke model at gprun-best parameters on the diag route.
  Cost: gprun-style batch = 12 libraries in parallel, 14-29 h each (~220 GB); 98 models ~ 8 iterations ~ 1 week per node.
  2026-12-09 investigations (node $W/dr4std/, reports + scripts in dr4std/inv/*, local copies omegaCen/dynamite_dataprep/_inv_20261209/):
  - smoke A (dr4std/smokeA, diag on DR4 pack, dr4mge gold library, gprun-best params): runs, solve 1.0 h, chi2_kin 558517.
    Split (inv/chi2split, reproduces solve to 4e-12): HST 499784 (82.5%; non-empty cells chi2/cell 1.53), Gaia DR4 53413
    (non-empty 3.0/cell, 5.3 in 1e-6..1e-4 mass cells), MUSE 3718 (1.24/cell), LVM 1602 (7.5/value), intrinsic 46347.
    Empty tail cells do NOT dominate (HST 3.8%, Gaia 0.3%). Params are the DR3/Laplace best, not DR4-tuned.
  - DR4 PM pack (inv/pm): sane for diag (no NaN/zero sigma, frame check passes, x-East 14.3), moments agree with
    profile_dr4_pm within 2 sigma; error-scale alternatives move sigma <= 2-3% -> no rebuild needed; 17/69 bins < 0.52
    stars/cell; h/sigma median 0.54.
  - DR4 MGE (inv/mge): adopted DR4 refit skipped the D67 2" sigma floor (sigma 0.83" Gaussian, slope -0.44 at 0.03 pc).
    Floored variant inv/mge/numdens_mge/products/dr4_floor2/: chi2 unchanged (800.33), slope -0.003, rho(0.03 pc) 1369
    (unfloored 1745, pre-DR4 floored 1561). 40 deg q floor accepted (user: literature i ~44).
  - RVS (inv/rvs, inv/rvs_blend): -5.87 km/s MUSE offset = 6-9 blended stars, not a zero point (RVS-APOGEE -0.10).
    Blending (G-G_RVS excess; = grvs_mag_is_valid False) inflates RVS errors at R<6'; cut 0.6/0.4 mag lowers inner-bin
    sigma by 0.5/1.2 km/s mean (bin 13 at 2.4': -2.0/-2.8), outer bins unchanged. Files must be renamed rvs_veldist_*.
  - smoke B (dr4std/smokeB, + RVS renamed rvs_veldist_*, fresh library, node-13): DONE 12-09 19:42, kinchi2 560841
    (smoke A 558517 -> RVS adds ~2300 over 24 bins x 26 cells incl. blended inner bins; per-set split not run).
    Harmless exit OSError (pymp tmp dir busy) after the table save.
  2026-12-10 GRID LAUNCHED (user "resume all" = both recommendations): node-11 tmux veldist-fitstat window dr4grid,
  log $W/logs/dr4grid.log, dir dr4std/grid (config.yaml = local experiments/fitstat/grid_config_dr4std.yaml, driver
  grid_run.py = gp_run.py with diag asserts, pack builder mkpack_grid.py). Pack dr4std/grid/input/NGC5139_dr4grid_xeast:
  smoke B pack + floored DR4 MGE (min sigma 2.0", min q_obs 0.766) + RVS R>=6' only (18 of 24 bins, 1554/2440 stars;
  dropped bins at 2.4-5.7', next kept 9.3'; ecsv meta nbins fixed to 18). Config: stage3 minus laplace/pm_laplace keys,
  + rvs set, q 0.20-0.75 step 0.05 minstep 0.025, ml 2.4-3.4 (start 2.955), q start 0.4084 (theta 44.6), fresh table:
  Sobol 24 then GP batches of 12, n_max_mods 98, n_max_iter 10, ncpus 12, escape-feasibility unchanged (surrogate
  rebuilt from the floored MGE, validated). Loads: veldist 166, hst_pm 1406, lvm 107, gaia_pm 69, rvs 18 bins.
  First batch = the smoke (new library, floored MGE): check libraries start and first solves give sane kinchi2.
  Not launched: +-1 sigma addback-mode runs (docs/addback-uncertainty.md) -- natural use of the other nodes.
  2026-12-11 INTEGRATION PROFILING & POOLED CHUNK SCHEDULER (node-11/13; inv/integ/{timings,retries}.txt):
  - Profiling (eu-stack on live dr4grid box chunk): compiler already -O3 -march=native -ffast-math; I/O negligible
    (~0.14 MB/s, 15 GB / 30 h); node-11 has no local scratch (12 GB free). ~95% CPU in DOP853 force evals: ~55%
    ip_accel (trilinear log-r grid), ~20% tp_accel direct quadrature inside r < 0.0032" near IMBH.
  - Retry finding (integ_shells2, 10 start pts x 27 dithers/shell on orblib_000_000, M_BH=3.5k): box_a5 (1e-5) =
    1656.5 s vs box_a6 (1e-6) = 1654.0 s (0.15% diff!); tube_a5 = 611.6 s vs tube_a6 = 735.6 s (+20% slower).
    Why: in shells 1-10, 253/270 orbits retry TWICE at 1e-5 (1e-5 -> 1e-6 -> 1e-7) and 270/270 STILL retry once at
    1e-6 (1e-6 -> 1e-7), while outer shells 15-30 + tubes have 0 retries at 1e-5 -> keep accuracy 1e-5 unchanged.
  - Per-shell cost/retry profile across M_BH: tubes flat across all 30 shells (~8.5 CPU-h, 0 retries s1-26). Boxes:
    at M_BH=3.5k (000_000, 294k retries) shells 1-10 dominate (peak s9, ~2 h/shell), s15-30 flat (~0.37 h/shell); at
    M_BH=71-88k (001_001 650k retries, 000_008 590k retries) peak shifts to shells 9-16 (up to 47k retries/13.5k orbs =
    3-4 retries/orb), tapering s17-20.
  - Implemented & verified in $W/veldist-fitstat/dynamite-pool (branch feature/pooled-orblib-chunks, untouched
    dynamite-6aa90a7 while dr4grid runs): energy-graded box chunking (orblib_box_chunks, orblib_tube_chunks,
    orblib_box_chunk_weights: energy_graded), deterministic interpolgrid_ready() binary check (eliminates N-way
    interpolgrid build races under start_grid), and PooledModelIterator (shared model-grouped LPT chunk pool +
    pipelined finalize + capped Pool(ncpus_weights) NNLS with dynamic total_cores budgeting + per-model table saves).
    Verified: all existing chunk tests + test_pooled_chunking.py + 3-model NGC6278 E2E (SHA-256 byte-for-byte
    identical across all 6 streams, exact chi2 match) + missing-interpolgrid gate test (8 chunks: read=8, miss=1,
    written=1, SHA-256 identical).
  - dr4grid Round 1 (node-11): ALL 18 Sobol models finished cleanly 2026-12-12 14:53 UTC (best kinchi2: 001_008 571,084,
    000_004 581,756, 001_003 604,954, 001_001 610,357). Switched cleanly to dynamite-pool PooledModelIterator (64 workers,
    24 energy_graded box + 4 tube chunks, 3x16 MKL NNLS, exact production Fortran binary so 100% SHA-256 identical to R1);
    launched dr4grid_r2 (8 GP models in Iter 2, all 8 interpolgrids built race-free, 64 chunks active).
  - 2026-12-12 ZERO-PHYSICS-LOSS FORTRAN SPEEDUP (node-13, $W/dr4std/inv/fort_prof/src_v14_godmode; exact 0.01" Plummer
    softening, 200 periods, 50k samples, DOP853):
    * Progression on m71k_s13 (orblib_001_001 shell 13, M_BH=71.2k, base=246.15s, 934 retries):
      v2 exact analytic Plummer BH outside grid -> 54.21s (4.54x);
      v3 + 3-const harmonic core r<=rmin (replaces 3.2M dqxgs calls, exact to 5e-12) -> 29.57s (8.33x);
      v4 + Catmull-Rom cubic in ln r -> 29.47s (8.35x, 8.2x better force accuracy);
      v4_dither_rtol + dither-inherited RTOL (reset per start pt -> chunk-independent, 934->20 retries) -> 15.53s (15.85x);
      v9 + radial-contiguous grid(3,nrad,nth,nphi) -> 14.10s (17.46x);
      v10 + post-integration overhaul (direct-to-bin velocity-contiguous histograms 229 MB->8.6 MB, fused
        aperture+velbin+hist_store, persistent file handles, O(1) qgrid_store, fused project_n) -> 12.25s (20.09x);
      v11 + compact L2/L3 (ln r, eta, xi) grid (zero atan2, zero exp via (rc^3+r^3)*(-a/x)) -> 8.52s (28.88x);
      v14_godmode (512x32x32 = 12.6 MB grid, 11.77s build vs 127s [10.8x], mean_err=5.60e-6 [3.5x MORE ACCURATE than base
        1.95e-5], max_err=2.40e-4 [2x better], CONTD8_ALL6 inline dense output, 65k Gaussian PSF pool + orbit-bbox culling)
        -> 7.02s (35.07x vs base!!).
    * Full-library sweep on orblib_001_001 (M_BH=71.2k): Boxes 30.73->2.37 CPU-h (12.95x), Tubes 3.07->1.66 CPU-h (1.84x),
      TOTAL 33.80->4.04 CPU-h (8.37x pure single-core CPU!!). Combined with PooledModelIterator: ~9 min wall/model on 28
      cores (vs 30.2 h in R1) and ~1.2 h/12-model round on 64 cores (vs ~37 h).
    * Completed fort_val_v14b_n13 (node-13, FULL 30-shell + NNLS validation):
      - 001_001 (M_BH=71.2k): 43.16 -> 4.47 CPU-h (Boxes 2.64h, Tubes 1.83h, 9.7x pure CPU); chi2 652,309.63 vs R1 651,955.43
        (+0.054%), kinchi2 610,580.25 vs R1 610,356.93 (+0.037%).
      - 001_008 (M_BH=5.7k): 20.90 -> 4.31 CPU-h (Boxes 2.41h, Tubes 1.90h, 4.9x pure CPU); chi2 613,808.43 vs R1 615,238.21
        (-0.232%), kinchi2 570,362.40 vs R1 571,083.93 (-0.126%).
      - IMBH Delta_kinchi2 (71k - 5.7k): R1 +39,273.00 vs NEW +40,217.85 (+2.4%, exact sign & magnitude).
  - 2026-12-12/13 END-TO-END DYNAMITE-TURBO PACKAGING, 12-MODEL ROUND PROOF & EXACT-F64 NNLS v2.1 ($W/dynamite-turbo, branch
    feature/turbo-round; clean publication-grade names: interpolgrid_v2, mild_graded, qgrid_light_only; all 5 datasets psf=0.0):
    * Fortran + I/O + scheduling commits (ab3d782, 6f5f552, 3eadfe6, 1d60e41, 326c4a6): vectorized Gauss-Legendre mass_qgrid
      (444s -> 0.7s, max_rel 2.43e-11), parallel start_grid ICs, opt-in qgrid_light_only (size_ql=1: qgrid 58 GB -> 3.6 GB =
      16x smaller, 0.00e+00 bit-identical density/histograms, merge 22+ min -> 1.6 min median, parent RSS 85.4 -> 1.7 GB),
      OpenMP scatter_pm_hist_f32_c (0.00e+00 bit-exact, Gaia PM 71.4s -> 4.4s = 16.3x), _init_weight_worker(mkl_threads).
    * REAL 12-MODEL 64-CORE BAYESOPT ROUND PROOF (turbo_round12_v2_n12 on node-12, 4 R1 anchors + 8 R2 candidates, exact-f64
      NNLS tol=1e-10): ALL 12/12 models integrated & merged in 3.33h (IC prep 3.4 min total), ALL 12/12 all_done in 4.03h
      (vs ~37h legacy Round 1 = 9.2x proven live!).
      - Science equivalence: 11/11 matched models vs production dr4grid (4 R1 + 7 R2 done in dr4grid_r2) agree in kinchi2 within
        0.009%-0.356% (median |Delta|=0.098%); orbit-family fractions match to 4 decimals (e.g. m02 77.5k: Tube+ 0.7619 vs 0.7619,
        Tube- 0.2136 vs 0.2136, Box 0.0245 vs 0.0245; 30-shell L1 mass diff 0.0025-0.0057); box retries 647,637 -> 20,746 (31x),
        tube retries 122,178 -> 4,480 (27x).
    * Exact-float64 NNLS v2.1 (merged into $W/dynamite-turbo, 36 passed / 10 skipped pytest): 16-thread OpenMP blocked Cholesky
      potrs_lower_f64_omp (943 -> 243 ms/iter = 3.88x, rel_err 3.89e-16; full ADMM 378.7s -> 147.0s), row-major C-order Gram
      (pack_kin_block_and_nnz_{f32,f64}_c, active_cols_rows_f64_c, gather_rows_cols_c_to_c + dsyrk(trans=0) + reusable
      _g_sub_buf, unified _feed_kin_chunks across all 5 sets; hst_pm [512:640] 440s -> 10.73s = 41x), plus MADV_SEQUENTIAL on
      memmap. Verified exact: chi2/kinchi2 diff = 0.0000 vs baseline; nnls_v21_light_n12 = 22.97 min (3.24x vs 74.52 min legacy,
      of which compute + warm seq I/O = 13.3 min = 5.6x -> projects ~2.05h/12-model round on 64 cores = 18x, ~4.4 min/model on
      128 cores, making 250-eval surrogate-preconditioned pocoMC <1 day and 1,500-eval direct pocoMC ~2-4.6 days!).
    * Verification plot suite (6 publication-grade PNG/PDF figures + HTML gallery):
      experiments/fitstat/speed/plot_turbo_validation.py -> experiments/fitstat/figs/turbo_validation/index.html.
- 2026-12-09 DECISION (user): M/L library reuse PARKED; paper 1 = standard veldist histograms + DYNAMITE chi2, Upsilon from
  integrated libraries. The Laplace/exact/h^p findings above (incl. the Laplace IMBH-Delta bias) are paper-2 material. Caveats: the "us" eval had MUSE sharpened (config_dx sed only swaps HST/Gaia), so compare MUSE/total only
  like-for-like; sharp eval Gaia = inf (8 Gaia stars p<=0 at these weights, not in the 2-star fallback list) -- Gaia grid
  was not refined, so this is the known coarse-Gaia issue, not a hf45 result. Write up in docs/row-accuracy-diagnostics.md.
- [x] 2026-12-08 omega Cen presentation figures: 26 slides (K kinematics, M maps, B PowerBin maps, P XP populations,
  D population dynamics, Y DYNAMITE) in omegaCen/gaia_dr4/results/presentation, scripts analysis/pres/, section 0 of
  dr4_gallery.html. Open: enclosed-mass slide needs extract_potential.py on the node for dr4prod; sign of HST/Gaia mt in
  M_2/Y_profiles not independently verified (shown positive).
- [x] 2026-12-08 XP 356 nm (CN 359 head) test (omegaCen/gaia_dr4/results/xp_m356/summary.txt): real 2P deficit (1P/1P null flat,
  also in APOGEE-label stacks) but adds ~nothing to C_m: AUC 0.836 -> 0.846 (+0.010+-0.005), per-star S/N 3x worse, partial corr
  at fixed C_m negative. Optional: 345-365 nm band +0.022+-0.007 AUC. Slides X1-X4 mark CN heads / H&K / CH / Mg b.
- [ ] 2026-12-09 NGC 1916: run1 vs run2 compared (compare/run12.py, .txt): SAME DOLPHOT crowded-field params; run2 = run1 minus
  f062_003/f087_019, Force1=1, ref F158, photsec recentred (auto_run2's 377-file download never completed). 93% of sources match
  (0.01" rms); per-filter zero-point offsets run2-run1 +0.006..+0.017 mag; scatter at err level; run2 loses ~2% good stars,
  mostly r>48". A default-parameter run does not exist yet.
- [ ] 2026-12-08 NGC 1916 Roman CMD (node-12 nneum/pesmith/ngc1916_roman, README.md): MAST Roman downloads opened ~14:25
  (401 before). 48 L2 cal (prog 1006, 6/filter x 8) in data/; DOLPHOT 3.1 Roman (software/dolphot_roman) running in tmux
  ngc1916 since 14:41, 64 threads, photsec +-550 px (+-60") on the F213 reference; converter patched for flight files
  (roman_asdf_to_fits_local.py: mid_time from start/end). Alignment: most images 100-400 matches, a few only 12-25
  (sig up to 0.55 px) -> check per-image residuals. cmd.py runs automatically after; then inspect cmd.png.
  Comparison target: Balakina+ 2026 (arXiv:2611.38157; HST GO-16361 F300X/F606W/F814W DOLPHOT + MUSE). Their centre
  79.65669 -69.40710 (ours 79.6567 -69.4069, 0.7" off); King rc 4.2", rt 122", Reff 11.7"; young = F814W<19 &
  F606W-F814W<0.6 (59 within 3"); RC F814W~18.5, blue HB ~20, MSTO 21-22; field 207 stars/arcmin2 at F814W<19.
  Their catalogue only "on Zenodo upon acceptance" -> reduce GO-16361 ourselves (MAST, public) for a star-by-star match.
  Planned: (1) CMD features on Roman bands; (2) radial distributions of young/RC/RGB vs their r_h (0.8/1.8/3.0 pc);
  (3) NDP/King fit (needs wider box than +-60" for background, their rt 122"); (4) differential-reddening map from IR
  colours; (5) HST 2021 -> Roman 2026 PMs (5 yr baseline) for membership.
  16:18 DOLPHOT run1 DONE: 59,464 sources, 28,872 pass type 1 / |sharp|<0.1 / crowd<0.5; all 8 filters. cmd.png and
  fig3_cluster_field.png (local copies ngc1916_roman/run1/). Cluster square: RGB, RC at F087 ~18.3, blue HB clump F087 ~20
  (F062-F087 0.1-0.3), MS to F087 ~23.5; field (r>50", 1.59 arcmin2 thinned to 1): young LMC MS diagonal, sparse RC, MS to
  ~24.5. Same features as Balakina+ Fig. 3. Caveats: field annulus is inside rt (122"), so some cluster contamination;
  alignment warnings for images 4 (f062_003) and 20 (f087_019), few alignment stars in several F062/F087 images.
  22:38 run2 LAUNCHED (node-12 tmux ngc1916run2, $P/run2, make_run2.py): same 48 run1 frames minus f062_003/f087_019 (46,
  symlinked), reference f158_009, photsec +-550 px on the Balakina centre, Force1=1, rest = run1 crowded set (FitSky=2,
  RAper 2, RChi 1.5, RSky2 3 10); then cmd.py, fig3.py (-0.35,0.05), ndp.py -> run2_post.log. Full 377-frame run NOT done:
  run1 errors at F087<21 are 0.002-0.014 mag, so more frames only help the MSTO/SGB (F087 22-24, errors 0.025-0.1).
  6 extra cal files from the aborted download sit in data/ (unused).
  16:22 NOT final: |sharp|<0.1 removed 54% of r<20" stars (90% at r<2"); Roman sharp is offset (isolated bright field stars
  median -0.07, core -0.17 = blends/alignment) -> fig3 v2 uses -0.35<sharp<0.05 (cluster 13.5k vs field 10.3k per arcmin2).
  ndp.py -> run1/ndp.png (F087<21): King fit r>6", rt fixed 122": rc 6.6+-0.6", Sigma_bg 0.288+-0.007 /arcsec2 (Balakina 0.29,
  rc 4.2"). Inside ~5" Roman reaches ~5/arcsec2 vs their ~20 -> crowding-limited core. bg degenerate with rt (box only to ~85").
- Addback uncertainty: docs/addback-uncertainty.md (negligible for IMBH; outer field up to ~580 in -2lnL with common-mode Gaia
  systematic -> +-1 sigma mode runs in the final grid).
- DECISION 2026-12-08 (user): equalities dropped; intrinsic rows stay DYNAMITE-style quadratic penalties; stiffness
  to be handled another way. The equality LP finished: C w = d, w >= 0 is INFEASIBLE (min L1 violation 0.34% of the target, dual-certified). DECIDED (user,
  2026-12-08): paper 1 = veldist; the exact per-star solver (direct_exact, sharpened rows, barrier_eq) moves to
  paper 2. Paper 1 must also solve the M/L rescaling (reuse_orblib_across_ml) problems for the veldist route
  (user, 2026-12-08); state of play: docs/ml-reuse-investigation.md.

## DR4 MP status 2026-12-02 21:55 CET
- Downloads: fastxp.py (parallel row-group byte ranges) makes the node about 10x faster. 28 of 41 targets done and local, including 5 OC controls. The M22 control XP is being refetched.
- xpcluster (REPORT.md): covariance-whitened clustering of XP coefficients fails. What works is e_3 (11 colours minus the sequence, projected to dHK/dCm/dCN) with a transfer logistic from omega Cen + 47 Tuc: blind AUC 0.90-0.96. The populations are a continuum. The OCs give K=1 (0 of 12 with XD).
- Kill-gate (escapers/killgate_summary.md): beyond r_J every cluster is NO-GO at G<17.65. Stage-2 XP run for NGC 3201/6752 (12-03) and 47 Tuc (12-06): NO-GO at the G<16.5 calibration; NGC 1851/362/M2 have no classifier and too few stars. Closed until a classifier calibrated to G~17.65 exists.
- Hierarchy on 4 pilots: pooled d(sT/sR) = -0.18+-0.056 (3.2 sigma), 47 Tuc-dominated. PROVISIONAL pending kinematics null mocks and radial-bin tests (review_anisotropy_signal.txt).
- M4 2P fractions are too high (0.85-0.95 vs HST 0.62): populations is diagnosing.

## DR4 MP status 2026-12-02 20:40 CET
- The node S3 fetch (s3fetch3) is past M4 xpctrl; 47 Tuc and M4 are local. The NGC 6752 aux/xpctrl rerun is with the data agent.
- Kill-gate, 47 Tuc (G<17): no excess beyond rJ_peri (0.4 of 22 stars); tail strip 4.5+-3.4. The escapers agent will redo it at G<17.65 with a likelihood window, plus M4, 6752 and 3201.
- Hierarchy power: only the pooled sign of dV (~2 sigma) is reachable. Slopes and tail composition are out of reach at the assumed amplitudes.
- Kinematics mock still biased by about 1 sigma in the dispersion differences; fix before any claim. agy review: mp_pipeline/review_killgate_power.txt

## Acceptance criterion

**Minimally correct = recover `v_mean` and `sigma` well, with properly
calibrated uncertainties.** (Peter, 2026-08-04.) If `h3`/`h4` cannot be
recovered well but the uncertainties are calibrated, that is an acceptable
outcome.

This settles the trade that has driven the last several rounds of work.
Loosening the `sigma3` prior buys h3/h4 coverage and breaks SBC; **calibration
wins.** Work aimed only at freeing h3/h4 is out of scope, which retires two
items that were previously P0/P1 (penalty order, mode-order split scale — both
measured, both ruled out). What remains is: pick the prior that passes SBC,
confirm `v_mean`/`sigma` coverage and efficiency survive it, and report the
h3/h4 limitation honestly rather than engineering around it.

## Now

### Gaia DR4 proper motions for the outer PM set (planned 2026-12-02)

DR4 released 2026-12-02 ~12:00 CET. Papers, converted to markdown: `~/Downloads/OneDrive_1_12-2-2026/*.md`
(key: 204 crowded field, 212 clusters, 215 validation, 283 SEAPipe, 297 content); draft data model:
`.../gaia_dr4_docs/gaia-dr4-draft-data-model.md`. Science plan around these steps (membership, density, kinematics, external
comparison): `omegaCen/gaia_dr4/PLAN.md`. Everything up to step 8 is data prep in
`omegaCen/dynamite_dataprep`; veldist code changes only in step 8. Done = v_mean, sigma, calibrated
uncertainties (h3/h4 not a gate).

Before data:
- [x] D0 (2026-12-02) `dynamite_dataprep/gaia_dr4_veldist.ipynb` built by `gaia_dr4/analysis/make_dr4_veldist_nb.py` from `data/veldist_input_dr4.parquet` (`analysis/veldist_input.py`: 34,038 cut-sample stars, raw PM + CF bias, s-scaled errors). DR4 systemic, R 120-2400", 71 bins x ~500 stars, grid from `recommend_grid_2d` (27x27, 111.45 km/s). Moment gate vs profile_dr4_pm passes (sigma ratio 0.999 R/T, vT sign 100%). Full fit launched 14:53 CET -> `NGC5139_input/gaia_dr4_veldist`. Original plan: New notebook `gaia_dr4_veldist.ipynb` + new `PREFIX`, templated on `gaia_veldist_refit_20261031.ipynb`
  (the one `export_stars_gaia_muse.py` runs; it patches cells by index). Untouched: `NGC5139_production_input` (Gaia v1,
  148 bins, width 114.19), `gaia_v2_noscale` (149 bins, 112.913, used by the refit/addback chain) and the exporter.
  Resolve which Gaia pack prod1 used; name prefix + md5. Re-measure the systemic PM (two values in use). Frame machinery unchanged (x-West, Jacobian, perspective term,
  rotation to PA_KIN); `pmcorr` -> `pmra_pmdec_corr`.
- [ ] D1 ADQL draft, one query cached to parquet, r 300"-VB21 outer edge: astrometry + covariance,
  `astrometry_origin`, `winning_source_id_astro`, `astrometric_duplicate_source_id`, `blended`,
  `ipd_frac_multi_peak`, `ipd_gof_harmonic_amplitude`, `ruwe`, `unreliable_astrometry`,
  `nu_eff_used_in_astrometry`, `tentative_parallax_bias`, phot + BP/RP excess (UDF; no column in DR4), NSS flags (`nss_*_supp` tables DO exist in the released DR4 schema, checked 2026-12-02),
  DR4 GC membership only for comparison (`cluster_members` expected 2027). Full ADQL: `omegaCen/gaia_dr4/research/01` §6. Also pull the r<300" HST-overlap ring for calibration,
  an off-cluster annulus at 3.5-5 deg with the tail sector masked (Kuzma tails reach 3.2-4 deg; a 2-3 deg annulus is contaminated) and nearby CRF4 quasars
  (low-density anchor for s). [Gemini review 2026-12-02]

After release:
- [x] D-const: AvdM10 (`centre.py`) + D = 5.494 kpc for all DR4 code. Checked 2026-12-02: DYNAMITE production (addback,
  HST notebook re-projected 11-05 with assert, MUSE imports centre.py) is already AvdM10; nothing to re-export. merged.parquet
  x_cart origin is 2.9" off (analyses only: recompute radii from RA/Dec when reused). 5.43 kpc users are analyses. PLAN.md G-const.
- [x] D-firstlook (2026-12-02) gaia_source 1.5 deg first look: `omegaCen/gaia_dr4/analysis/firstlook.py` -> `results/firstlook/`.
  Systemic PM (-3.249, -6.722); provisional sigma_R/sigma_T 15.4/13.1 km/s at 4' to 5.3/5.7 at 40'; CF-AGIS raw offset +0.5 (pmra), +0.2 (pmdec) at G 17-20, Table C.1 overshoots (window medians, amplitude indicative).
- [x] D-membership-POC (2026-12-02) `omegaCen/gaia_dr4/analysis/membership_poc.py` + `membership_diag.py` -> `results/membership_poc/`.
  XD field (60-90' ring, provisional) + perspective-exact cluster mean, per G slice. 96.9% agreement with VB21; member parallax
  0.1846 mas after subtracting tentative_parallax_bias (1/D 0.1842; raw 0.1247) -> sign convention confirmed (subtract).
  Core (R<5') AGIS/SEA winners rejected at 5-98% (rising with G), CF <2%: AGIS/SEA formal errors too small in crowding -> C4/C5 before any core kinematics.
  Next: field from the 3.5-5 deg annulus (q6 queued on ARI), error rescaling s(G, Sigma, origin), CMD term, bootstrap.
- [x] D-errscale-oMEGACat (2026-12-02) `analysis/error_scale_omegacat.py` -> `results/error_scale/`; notes `research/12_haberle25_implications.md`.
  sigma fixed to Haeberle+25 Table 2 (95-346", eta=0.06): s_CF 1.1-1.4, s_AGIS 3-4, s_SEA 3-10. Explains the core rejections.
  Mixture v2 (rotation, sigma_R/sigma_T, sigma tied across G via m^-eta, elliptical annuli, s(origin,G,Sigma)) is next; validate vs oMEGACat hq members.
- [x] D-membership-v2.1 (2026-12-02) `analysis/membership_v2.py` + `membership_v2_diag.py` -> `results/membership_v2/` (Gemini review in gemini_review.md).
  sigma matches oMEGACat VI to ~3% at 2-5', v_R ~ 0, HST members 98-99.9 % recovered, VB21 98.1 %. SEA excluded (P NaN).
- [x] D-membership-v3 + kinematics split (2026-12-02): v3 = v2.1 + 3.5-5 deg field; kinematics on the low-error cut sample (analysis/kinematics_cut.py)
  matches oMEGACat VI Table 2 to +0.5 % / +0.2 % (rms 4 %) on its exact bins: non-circular. v2.1's 3 % match was circular (free s_CF gives -13 %). See research/12.
- [x] D-kin-next (2026-12-02): v_R vs HST (no CF radial bias; +-0.09 dipole at 1-2' = local CF PM offset, now fitted), outer v_R not significant,
  final profile with systematic budget results/kinematics_cut/profile_dr4_pm.ecsv.
- [x] D-profiles (2026-12-02): analysis/profiles_dr4.py -> omegaCen/gaia_dr4/results/profiles/ (P0-P4: density by G, sigma_R/T/LOS, sigma_T/sigma_R + beta, rotation), D = 5.494 kpc; matches oMEGACat VI PM and MUSE LOS where they overlap.
- [x] (2026-12-03: gaia_dr4/analysis already 5.494 in code; remaining 5.43 users in dynamite_dataprep/relative_pm switched to `centre.D_KPC`; see DR4 prep entry below) Distance constant: summary_plots.py, firstlook.py, dr3_vs_dr4.py, membership_poc.py hard-code 5.43 kpc; G-const says 5.494 from one constant. Fix before any km/s number is quoted.
- [ ] gaia-io (github.com/saharsh1/gaia-io): per-source DataLink fetch of epoch products (epoch_rv_single, epoch_spectrum_rvs, epoch_spectrum_xp) for RVS members; mean XP/RVS come from Globus.
- [ ] Profile follow-ups (research/12, 2026-12-02 inspection): completeness-corrected density inside 3' (HST/oMEGACat); smooth s_AGIS(R) beyond 25'; LOS/PM distance only through an anisotropic model; flag core P<0.1 high-|dPM| stars as bad astrometry; finer RVS LOS bins once more RVS stars are in.
- [x] 2026-12-02 DR4 veldist 2D run: 71/71 bins solved, no failures, DYNAMITE roundtrip OK (`NGC5139_input/gaia_dr4_veldist`, x-West; convert_datapack before DYNAMITE). veldist sigma / moment profile median 1.009 (gaia_dr4/results/veldist_dr4/V1). DR3 vs DR4 veldist (analysis/dr3_vs_dr4_veldist.py, results/dr3_vs_dr4/V1-V5): DR4 sigma is 0.97-1.00x the s(G)-scaled DR3 pack (gaia_v2) at 8-20' but 0.91x the unscaled gaia_v2_noscale pack -> the unscaled DR3 pack overestimates sigma by ~8% (supports the DR3 s(G) error scaling); per-bin sigma uncertainty ~0.28 vs ~0.55 km/s; DR4 reaches 3.6-33'.
- [x] 2026-12-03 DR4 first DYNAMITE model prep (decision: DR4 Gaia PM pack replaces gaia_v2_noscale in the refit/addback chain).
  Distance: `centre.D_KPC = 5.494` added (omegaCen/dynamite_dataprep/centre.py); relative_pm/outer_cuts_compare.py (KMS), outer_fields_lf.py (isochrone mu 13.67 -> 13.70, imports D_KPC), outer_ring_experiments.py (text), veldist faststar/quality_sample.py (comment) switched; rotation_profile_data.py keeps 5.43 on purpose (converts the PUBLISHED oMEGACat table, asserted to 0.07 km/s) and rotation_los_pm_check/global_agreement inherit it. Regenerate (stale at 5.43): gaia_dr4/results/firstlook/firstlook.md, results/membership_poc/membership_poc.md (both written before the 18:03 fix; provisional), relative_pm/outer_cuts_compare.txt, outer_ring_experiments.txt, outer_fields_lf.txt + outer_fields_mass.npz (NOT re-run). All DR3/DR4 veldist packs and every DYNAMITE config already use 5494 pc.
  New config `omegaCen/dynamite_dataprep/NGC5139_config_addback_dr4.yaml` (copy of addback_fine; input `NGC5139_addback_dr4_input_xeast/` = addback_fine pack with gaia_veldist_* := gaia_dr4_veldist_xeast, 71 bins, 27x27; output `NGC5139_addback_dr4_output/`). Loads in DYNAMITE (pm-recentre). NEW orblib required (Gaia apertures changed; the relative_fine library cannot be symlinked). Coverage (relative_pm/dr4_gaia_coverage.py): DR3 pack pixels 318-1513" (centroids 1.3-27.6'), DR4 106-2406" (centroids 3.6-33.2'); HST pixels to 351": no gap; DR4 overlaps HST over 106-351" (Gaia and HST then share stars: expect double counting there; DR3 had ~0 overlap) and adds 1513-2406" outside.
  grid_test on DR4 bins (work/dr4grid/grid_dr4.npz): plain-row sigma bias K=17 -0.410, K=25 -0.194, K=27 (current) -0.170, K=33 -0.112 km/s; sharpened rows +0.008 / +0.003 / +0.005 / +0.002 (mean-velocity bias <=0.001 median). Recommend K=27 (already fitted, cache valid) with sharpened rows; K=33 buys nothing for sharpened rows and costs 1.5x cells.
  D9 export done at K=27: experiments/fitstat/export_stars_gaia_dr4.py -> experiments/fitstat/work/dr4rows/{plain,sharp}/{xwest,xeast}/ + raw_bins.pkl (pm1, pm2, cov per bin, x-West km/s). Gaia-only pack (frame check reports INCONSISTENT only because LOS sets are absent). 32,253 stars, sharpened rows have 51.6% negative stored entries (min -0.097): PLAN F negative-entry criterion still to judge. Regrid check: see below.
  Regrid on node (veldist-fitstat/regrid): 74/74 models finished 11-19..11-21 (v4 + profile-fill, per-star statistic on MUSE/HST/Gaia, Gaia = DR3 noscale pack, input prod/input/NGC5139_perstar_xeast), results/*.npz 74, logs 74, lanes 25/25/24; no process running. Best orblib_001_001/ml02.96 (see regrid entry above).
- [x] 2026-12-03 DR4 inner-edge fix (supersedes the 71-bin numbers above). DR3 inner cut: stars r >= 300" (gaia_veldist notebook R_INNER = 300, PLAN C4 "HST owns r < 300"), deliberate. Cross-match of DR4 pack stars (R 120-351") with oMEGACat HST (positions propagated to 2017.5 with HST PMs; HST position epoch fitted 2008.4; common 0.11" frame offset removed; relative_pm/hst_dr4_overlap.py): matched <= 0.1" fraction 120-160" 78%, 160-200" 77%, 200-250" 53%, 250-300" 41%, 300-351" 12% (chance ~6%), 120-351" 56%. Double counting is real below 300", so the DR3 convention is applied: relative_pm/dr4_inner300.py drops stars r < 300" (2,067), reuses cached solvers for untouched bins, re-solves the 4 bins that lose stars (0,3,4,5: 169/203/168/425 stars left, veldist fit_all_bins_2d, same grid K=27), drops 2 bins left with < 100 stars (1,2), masks emptied cells. New pack NGC5139_input/gaia_dr4_in300_veldist(_xeast): 69 bins, 30,035 stars, pixel r 289-2406", centroids 5.7-33.2'; installed as gaia_veldist_* in NGC5139_addback_dr4_input_xeast (config comment updated). Star rows rebuilt for this pack: experiments/fitstat/work/dr4rows_in300/{plain,sharp}/{xwest,xeast}. The orblib must be built on THIS pack's apertures.
  Node jobs prepared, NOT launched: omegaCen/dynamite_dataprep/node_dr4/ (smoke config with tiny orblib nE6/nI2 5/nI3 4, full config, job_smoke.sh, job_full.sh, sync_and_launch.sh with rsync + launch.sh lines; env = $W/../ENV_mkl python + $W/dynamite-fitstat fork, nice 19 via launch.sh). Launch smoke first; full only after dr4_smoke.exit = 0.
- [ ] OPEN DECISION (per-star run): sharpened DR4 rows have a large fraction of negative stored entries (51.6% on the first 71-bin export, 57.2% on the 69-bin r>=300 pack; min -0.097; every star has at least one). Decide whether the Laplace statistic runs on sharpened rows (grid bias +0.005 km/s at K=27) or unsharpened rows (-0.170 km/s at K=27; -0.112 at K=33), and how negative cells are treated in the exact/Laplace terms (PLAN F criterion).
- [ ] DR4 veldist follow-ups: convert_datapack to x-East; include spatially correlated DR4 systematics in the budget; decide whether the DR4 pack replaces gaia_v2_noscale in the refit/addback chain (that chain uses the unscaled DR3 pack).
- [x] 2026-12-02 RVS epoch RVs (70,195 transits) + mean RVS spectra for all 3,468 RVS stars with P>0.5 via the public S3 bulk repo, row-filtered (analysis/gaia_bulk.py from user bulk.py, analysis/bulk_rvs_fetch.py -> data/rvs_epoch_single.parquet, data/rvs_mean_spectrum.parquet, 29 MB). Next: binary flags / RV variability for the 81 low-v members.
- [x] 2026-12-02 XP via GaiaXPy 3.0.0 (DR4 support; installed in env main): data/xp_members_coeffs.parquet (analysis/xp_members.py) = 195,475 P>0.5 members, coefficients + errors + correlations (full covariance), streamed from the local Globus copy. Smoke test OK: get_inverse_covariance_matrix (BP 51x51, RP 55x55), calibrate (685 samples, with_correlation), generate (31 DR4 systems incl. Pristine CaHK, HST HUGS, JKC, Stromgren). Work in coefficient space (inverse covariance / chi2, synthetic photometry with propagated errors); sampled spectra only for display. Caveat: bp/rp_n_relevant_bases is 1-2 for many faint stars, so truncation=True would collapse them -- default truncation=False.
- [x] 2026-12-02 XP figures X1-X12 (omegaCen/gaia_dr4/analysis/xp_figs.py, results/xp_figs/). GaiaXPy conventions verified: generate() is a linear projection of the coefficients with full covariance (synthetic photometry = coefficient-space work, not sampled spectra); covariance C = diag(err) R diag(err), R packed strict-lower row-major; get_inverse_covariance_matrix/get_chi2 carry an extra std^2 vs that C (undocumented); DR4 input_correction is applied inside calibrate/generate but NOT to raw Archive coefficients -- coefficient-space fits must apply correct_coefficients themselves (X12 does).
- [x] 2026-12-02 XP population separation, coefficient space (omegaCen/gaia_dr4/analysis/xp_popsep.py -> results/xp_popsep/): top-hat fluxes f = W c with exact covariance W C W^T (reproduces gaiaxpy.calibrate flux to 3e-16, flux_error to 3e-7); exact Cm errors are 1.21x the uncorrelated-sample approximation xp_chromosome's noise_model uses. Matched to Meszaros+21 APOGEE (958) and Johnson+10 (606). Cm = m380-2m430+mRP at fixed G, colour, [Fe/H]: slope vs [Al/Fe] +0.165+/-0.005 mag/dex (32 sigma, N=806), vs [N/Fe] +0.232+/-0.021 (11 sigma); 10-90% abundance range / residual rms ~3 -> 1P/2P separable. Residual rms 0.075 >> meas. err 0.02 (extra scatter, not noise). Cm_NH (340 nm) useless (err 0.05-0.13, rms 0.46). HK = m395-m500w100 tracks [Fe/H] (+0.47 mag/dex). P4 chromosome map (R>10', 11.5<G<15.5, 1,261 stars) shows the Al-rich sequence.
- [ ] XP CaHK inner drop is systematic, NOT a population gradient: HK residual falls ~0.3 mag from R>14' to 3-5', also in IPD/RUWE-clean stars, and its sign (more 395 nm flux inward) is opposite to the known metal-rich central concentration. Retracted the earlier "mostly blending via coefficient chi2" argument (that chi2 is high for chemically distinct stars too; never use it as a quality cut). Population work: R>10' (flat beyond ~14'). X10 title corrected (negative dhk = MORE 395 nm flux, not stronger CaHK). Next: mixture model on (dHK, dCm), 1P/2P kinematics with the PM/RV samples; quantify residual Cm scatter (He/C/Teff).
- [x] 2026-12-08 XP 1P/2P v2 (omegaCen/gaia_dr4/analysis/xp_pops_v2.py, results/xp_pops_v2/summary.md): the v1 deficit against Dondoglio was mostly the 2P definition ([Al/Fe]>=0.5 vs an empirical >=0.3 match; their exact cut is unconfirmed) plus 2-component XD underfitting (BIC prefers K=6). v2 = gradient-boosted p(2P) on 4 XP indices, errors, G and lnR, 5-fold cross-fit on APOGEE labels; held-out acc 0.80, AUC 0.89. Fractions 0.63 (5-8.4'), 0.59 (8.4-10.5'), 0.50 (12.4-16'), 0.34 (30-50'). sigma_T/sigma_R by population: 2P-1P = -0.10+-0.10 at 5-8', about -0.25 at 8-22'. Gallery section 4 rewritten (Q3,Q4,Q2,Q1).
- [ ] XP v2 caveats: lnR is a classifier input (the R-free variant is plotted in Q3; differences 0.05-0.10 at small R); CN and Cm_NH errors treated as independent; no bootstrap draws in pops_v2.parquet.
- [ ] RVS vs model R2: dumplvm2 done 2026-12-08 (dr4prod/plots/model_lvm_dr4prod.npz; median model-data in LVM v +0.45, sigma +0.09 km/s); R2 now uses LVM apertures beyond the MUSE edge (17/24 RVS bins compared): MUSE-matched (5 bins) median model-RVS dsigma +0.78, dv -0.22 km/s; LVM-matched (12 bins) median dsigma +0.08 (rms 1.4), dv -0.47 (rms 1.3); residuals ~1.2 RVS error rms. Approximate; proper refit with RVS as a kinematic set later.
- [ ] (superseded: Globus 2105c3af SUCCEEDED, 21.2 GB local) Spectra: when Globus task 2105c3af lands, run subset_spectra.py (members P>0.5) -> XP/RVS member files; then PLAN G (XP populations) and LOS (RVS).
- [ ] (old v3 list, remaining) CMD term, s_CF calibration outside 346" (s_AGIS bright 6-9 at 6-17' is a symptom),
  faint-star parallax offsets in the core, PA-quadrant + bright-AGIS-only check of sigma_T > sigma_R beyond 20', bootstrap errors (Hessian errors too small).
- [~] Globus (CCA mirror c2743934-...): task c5683b76-ee48-11f1-b595-0effc68fde15 -> `gaia_dr4/data/globus/`: CF source (NGC5139 regions), CF coverage map,
  CRF4, GaiaSourceEnvironment + XpSummary (1.5 deg), GaiaSource (5 deg), ~5.1 GB. ESA q3/q9 pulls stopped (superseded).
  Second task 782ebe97-ee49-11f1-9d21-02ffe3faed53 (1.5 deg): AllSourceFlags (=q2), AllSourceMatch, AllSourceRvs (=q8), Dr3Neighbourhood (=q10),
  CrowdedFieldSourceEnvironmentMatch (whole, =Q4 dedup table). ARI q2/q10/q8/q6/q1b jobs stopped (superseded by Globus). Both done (5.5 GB).
  Third task 2105c3af-ee4d-11f1-abdd-0effc68fde15: XP continuous mean spectra + RVS mean spectra + RVS epoch parameters (single) for regions A2031/A2033
  (hold 99.9 % of P>0.5 members), ~21 GB. Next: subset to members into data/xp_members.parquet, data/rvs_members.parquet.
- [ ] D2 Check final data model + known-issues page against D1 (draft is June 2026); PLAN.md section R checklist.
- [ ] D3 GATE (run on the D4-cut, preliminary-D6 sample, not the raw query): per existing outer bin, DR4 vs VB21 star count and median err/sigma. Decides adoption, re-runs
  `recommend_grid`/`cell_per_sigma_for` (K=17 pin is DR3), tells whether GAIA_OUTER's coverage failure was DR3.
- [ ] D4 Cuts: AGIS baseline beyond 300"; CF only where it wins on precision (r < ~12'), after the NGC 5139 Table C.1
  correction (204 App C: pmra += -0.097 G + 1.093, pmdec += -0.038 G + 0.453), validated CF-vs-AGIS in the 8-16' ring,
  and a no-CF sensitivity run; SEAPipe excluded from kinematics (no corr columns); dedup on
  `winning_source_id_astro` and `astrometric_duplicate_source_id` (null or == source_id); `blended`==0,
  `ipd_frac_multi_peak`<=10, `ipd_gof_harmonic_amplitude`<2; drop NSS orbit/acceleration stars;
  `unreliable_astrometry IS NOT TRUE` (null for non-AGIS); no DR3 RUWE thresholds (DR4 example 1.15).
- [ ] D5 Error scale: rerun `relative_pm/error_inflation_pm.py` with DR4 in place of VB21 (WITHIN works at
  r>300" without HST; PAIR vs oMEGACat in the overlap). Fit s(G, density) per `astrometry_origin`, robustly (core width, not RMS: binaries), anchoring the
  low-density end with CRF4 quasars and outer WITHIN, not HST alone; check normalised residuals along the error-ellipse
  major/minor axes (scalar s assumes isotropic inflation). WITHIN only constrains s where err is not << sigma. Priors:
  1.08 quasars, 1.3 M4-vs-HST (215), bright-end +10%. Report the normalised-residual tail fraction
  (Gaussian 0.20% beyond 3x median; quasars 0.67%). HST frames are relative: PAIR constrains the slope of any
  magnitude bias, not its zero point.
- [ ] D6 Membership from parallax (bias-corrected), CMD, position; proper-motion term loose or none. Threshold
  test (incl. `probs_final_0` vs `_1`, 0.5 vs 0.7): sigma and tail weight in outer bins must not move.
  Choose the G limit deliberately (deeper DR4 = different tracer mass mix; DR3 comparisons at matched G only):
  v_mean and sigma in G slices (RGB <15.5, SGB/TO 15.5-17.5, MS >17.5) and median G flat with radius. Field
  stars at large r: measure the residual contamination with the D1 annulus; it decides D8's contamination term.
- [ ] D7 (after D8) Fit, then checks: residual mean PM flat in G and radius (fake rotation), agreement with HST in the
  overlap ring. Bin-mean systematic floor: DR4 small-scale PM systematics are 3-4 µas/yr (~0.1 km/s), not the
  LMC-based estimate; crowding dominates.
- [ ] D8 veldist: measured DR4 profile; `_draw_stars` resamples real covariances incl. correlation (= 2D
  Phase 2 below); slow gates with XLA_FLAGS, read the summary line. Field-mixture term L = f (M p)/h^d + (1-f) F
  (PLAN.md G-field): M is cell mass (erf differences), so the 1/h^d is needed against a field density F; unit test that
  f is grid-independent; slow gates incl. SBC with injected field contamination.
- [ ] D9 DR4 star-row export: unsharpened + sharpened rows + raw per-star data (statistic DECIDED 2026-12-02:
  exact per-star extended-Poisson likelihood as for HST, with per-aperture field fraction f_a from the DR4 field model;
  rows provisional, default unsharpened on a finer DR4 grid, decided by grid_test K=17/25/33, sharpened negative-entry
  fraction and library noise: omegaCen/gaia_dr4/PLAN.md F) + `dynamite_frame.convert_datapack`. Rerun
  `experiments/fitstat/grid_test.py` on DR4 bins before fixing K (plain-row Sheppard bias -0.395 km/s at K=17 in DR3).
- [ ] Optional RVS LOS track outside MUSE, only if MUSE leaves a coverage gap: `rv_invalid_reason`==0,
  drop `rv_single_method_used`==5 (scan-angle substituted, blends), `radial_velocity_sys` where
  `has_systemic_rv`, `rv_chisq_pvalue` + robust stats, `rv_nb_stat_transits_robust`>=10, alias epochs,
  error scale and zero point vs MUSE.

### Fit statistic for DYNAMITE (branch `feature/fit-statistic`, started 2026-11-16)

Design and results: `docs/fit-statistic-design.md`. Scripts: `experiments/fitstat/`.
Baseline = addback + diagonal floored χ². DYNAMITE side: fork branch
`feature/pm-fit-statistic` (from `origin/master` c1b0acb).

- [DONE] Part A (open_edges option, `veldist.fitstat`, star/h0 export; closed grid, ruling 2026-11-16).
- [RUNNING] C1 synthetic six-version comparison and C3 v4 rescoring on astro-node-12 (`veldist-fitstat/`).
  First C3 result: rankings flip between baseline and Laplace/exact (radial reweighting); see design doc.
- [ ] Real-aperture bootstrap + fast-star injection (about 20 HST apertures).
- [ ] Revisit the fast-star component of the likelihood (user 2026-11-24): drop the z = 0 constraint and let the
  fast stars follow a 3D distribution around the IMBH instead.
  The z weighting must be the conditional of stars at that speed, p(z|R,v) ∝ ∫f dv_z (zero beyond r where
  v_esc = v, concentrated on the IMBH), NOT the all-star density (flat over the ~90" core -> spuriously strong).
  Routes: Eddington f(E) from the model's own rho, psi (potential-only); orbit-library DF (real target);
  condition on the speed selection; drop the mass-minimising IMBH offset (inconsistent with the kinematics).
  Plan: docs/fast-star-term.md (2026-11-24): post-hoc term on the M_IMBH profile, conditional on the quality
  sample, DF from re-integrating non-zero-weight orbits with a central (v2D,|vlos|) histogram set; IMBH position
  marginalised; needs the kinematic calibration factor kappa (library noise, frozen-curvature bootstrap, E2 mocks).
  [2026-11-26] First real table (orblib_006_002, M 2.46e4; $W/faststar/table_006_002.npz, 45000 orbits
  re-integrated in 16 chunks). Term (a), quality sample R<10" (2491 stars, 9 selected, ~3.5 contaminants
  expected): raw table chi2 182.9 centred / 185.5 position-marginalised; 2-cell-smoothed 196.9 / 198.7.
  PROBLEM: smoothing inflates the tail. Expected selected members 16.5 smoothed vs 2.5 raw (observed 9, ~5.5
  members): a 10 km/s Gaussian moves mass across the steep fall-off at the 63 km/s cut (the cell-mass tail bias
  of CLAUDE.md). P_s2 must not be used for term (a); need a tail-preserving smoother (e.g. smooth log P along v,
  or more orbits / analytic tail fit). Star A candidate (532867, R 0.26", 114 km/s) is well inside the model's
  support (member density 1.2e-4 vs contaminant 2.9e-6); 540652 (217 km/s, 4.7") and 537761 (110 km/s, 9.75")
  are contaminants under this model. A chi2 profile needs tables for several M (one ~18 h re-integration each).
  Bug fixed: fast-only runs write the 2D stream to *_losvd_hist.dat (56a29b3).
- [ ] Phase 2 gate: rescore finished v4 models, baseline vs Laplace, along the IMBH profile.
- [DONE] Time one production solve: `docs/laplace-solve-performance-record.md` (dsyrk ~70%).
- [DONE] Speedups A (row-space rows), B (fused capture, cell-space chi2), D1 (KKT working set) in the fork
  (f253678..9835e9c); analysis `docs/laplace-solve-speedup-analysis.md`.
- [DONE] s1a node acceptance run of A+B+D1: passes (solve 4.0 h vs 14.3 h; per-set chi2 within 4e-4 of prod1,
  E 0.004 / 0.002, working-set gap 0 after one violator round). Record sec. 7.
- [ ] **After the speed work (user 2026-11-19): re-solve all finished v4 models (the 50 of fig r6) AND the 24 profile-fill models (user: both) with the full
  per-star (Laplace/Fisher covariance) statistic on every veldist set (MUSE, HST, Gaia; LVM has no star rows and
  stays diagonal)**, settings as the accepted s1 runs. Replaces the rescored-at-v4-weights profile in r6.
  READY (11-19): `$W/regrid/` set up by `regrid_setup.sh` (74 private copies, all orblib markers match, config =
  prodone + kappa 10 + FRAC 0.6); lanes `regrid/lane{1,2,3}.txt` (mass-interleaved); runner `regrid_lane.sh W LIST FORK`.
  s1d validated 6aa90a7 (0.95 h, exact to 5e-4); E not taken. ~1 h/model at 16 threads.
  [DONE 11-21 ~03 local] all 74 in, lanes exit 0; all pass (weights sum 1, >=0, E < 0.05, final gap 0). Best
  orblib_001_001/ml02.96 (20k) 14688.96. GP profile (paper_figs/r6_regrid_profile.py, LOO rms 478): min 23.9k;
  +370 at 10k, ~+800 below 6k, +2170 at 57k; M(<5") min 24.9k, M(<20") min 32.1k. Paper r6 + IMBH section
  updated (paper e997443). Was: lanes 1-3 (tmux regrid_l1/l2/l3) since 11-19 15:05 / 15:53 / 16:37 local. Results
  `$W/regrid/results/<model>.npz`, per-model logs `$W/regrid/logs/`. Lanes skip finished models (relaunchable).
  First result verified (orblib_000_003/ml03.06): weights sum 1, 16842 > 0; E 0.0040/0.0025; mass chi2 26155
  (s1d model 26836); 2 working-set rounds (gap 0.086 -> 0 with 1 column added); 1.46 h at load ~165. Next:
  r6 from the regrid + enclosed mass M(<r).
- [ ] **GP run under the per-star statistic (user 2026-11-20)**: once the 74 regrid models are in, let the BayesOpt
  GP (v4 settings: qLogNEI, trust region, escape feasibility) continue from them. User: batches of 12 (48 cores),
  2 batches (24 new models) then stop for a look; e1s1-3 stopped (11-20 21:30 local), rss1-4 kept.
  `gp_setup.sh W` -> $W/gprun (config: 12 libs x 2 chunks, 3 solves x 16 MKL threads, n_max_mods 98, n_max_iter 2,
  warmup_mode sobol so no axial replay; table: kinchi2 = chi2_kin, chi2 = chi2_tot, profile-fill rows marked done);
  `gp_run.py` = v4 driver minus profile rounds/plots. Before launch: one-model pool-solve test on a scratch copy
  (orblib_001_001 weights removed, n_max_iter 0: kinchi2 must return 14688.96 in ~1 h at 16 threads); after
  launch, read the 12 proposed rows at once (no duplicates, no axial points) and diff one new infil vs v4.
  Stage 3 (user 2026-11-23): after the 2 batches, one profile-fill iteration of 12 hand-placed models
  (gp_profile_fill.py -> profile_fill.ecsv: GP-mean minimum over the other six at M_IMBH 3.5k..75k, dense below
  15k; then gp_run.py config.yaml --profile-fill profile_fill.ecsv). 11-21: first test failed at the statistic
  assert (cmp_list[-1] is the escape term; fixed fa02e03); test rerun gptest2 PASSED 11-23 00:35 local: kinchi2 14688.963 (expect 14688.96), 1.3 h. GP run 11-23 05:18 local failed at the first orbit library: the fork has no compiled Fortran -> legacy_settings.directory = dynamite-escape-feasibility/legacy_fortran (sources identical). First batch kept only 4 of 12 proposals (8 duplicates of existing rows; v4 always 12/12) -> n_max_iter 6 so n_max_mods 98 still yields 24. Failed iteration removed (table back to 74; copy gprun/all_models.failed_iter6.ecsv). Relaunched as gprun2 05:22 local; iteration 6 (4 models) runs ~20 h on the loaded node (box chunk c0 with energy retries) -> user 11-23: stop after iteration 6 (laptop watcher work/gprun_stop_watch.sh kills at the 'iteration 7' log line, after the table save; precheck NO-GO on load for a node-side watcher), remove any iteration-7 rows, then gp_profile_fill.py and stage 3 (gpfill) after a precheck.
- [ ] **Orbit-library noise (paper Uncertainties, needed for the M_IMBH error bar).** Free upper bound now: the GP
  white-noise term on the 74 regrid models is sd ~98 in -2lnL (includes surrogate misfit; y sd 1960), vs the 725 gap
  best -> second. Direct measurement when the node load allows: the start grid is deterministic (start_grid.py, no seed;
  dithering is a fixed sub-grid), so make replicas of orblib_001_001 (ml 2.96) by shifting logrmin/logrmax by
  +-1/3 of an energy step (and one with dithering 3 -> 4), 3-4 libraries x (~2 chunks, ~6-20 h on the loaded node)
  + one Laplace solve each (~1.5 h, 3 x 16 MKL). Scatter of kinchi2 = the library term.
- [ ] Laptop findings 11-23 (regrid_sets.py): HST carries a median 90% of each model's gap to the best; the best
  model fits MUSE/HST/Gaia better than all 73 others but LVM worse than all 73 (by 96-301), and its excluded mass term
  is worse than 54 of 73. Best is the only model with ml < 3.05 (2.96): check whether lower ml trades LVM rotation.
- [ ] From the regrid: report the enclosed mass M(<r) at a few resolved radii (e.g. 1", 5", 20") next to
  M_IMBH (finite-radius quantities are robust where asymptotic ones are prior/degeneracy-limited: Miyazaki et al.
  2026, arXiv:2611.17835, cited as \ps in the paper's Discussion and hold-out subsection).
  M(<r) of all 74 models done (enclosed_mass.py -> $W/regrid/mass/enclosed_mass.npz, local work/regrid/mass/):
  non-IMBH mass inside 1" is 5-170 Msun (so M(<1") = M_IMBH), inside 5" 0.5-5.5e3, inside 20" 0.6-2.2e4 Msun
  (sBH mscale/rscale). [DONE] profile against M(<5"), M(<20") in r6 (see regrid entry).
- [ ] Next speed levers (user 2026-11-19: speed work before any more node science runs): 16 threads; avoid the
  second working-set round (log violators' dual rank first); D2 (working-set pass 1) after the 16-thread profile.
  [DONE] s1b: passes, 2.13 h at 16 threads; FRAC 0.6 avoids round 2; copy fixes 3a4bd95, 2636fae.
  [DONE] s1c passes: 1.16 h (2636fae, FRAC 0.6, one working-set round). Compact rows done
  (6aa90a7, not yet on the node). Left: E (float32 ssyrk), D2/C.
- [DONE] LOS-only fit, PMs predicted (Kranjcevic / Hogg): `docs/los-only-prediction.md`. LOS data do not predict
  the PMs (HST 3-9x, Gaia 2-4x the joint statistic; Gaia anisotropy gradient reversed); lower ridge fits LOS
  better and predicts PMs worse; LOS-only IMBH ranking flat 10.7k-56.4k.
- [DONE] LOS-only at ridge 0.003, all six libraries: ranking still flat 10.7k-56.4k (best 34.5k), PM prediction worse.
- [DONE] Exclude-HST and exclude-Gaia (nogaia1, regrid config, 11-19). Gaia held out: MUSE/LVM/HST 551/1668/10865,
  Gaia predicted 2902 vs 1483; sigma_T/sigma_R fine, outer rotation too slow (1.9 vs 3.6 at 970", 0.5 vs 1.7 at
  1370"). r12 + paper sec. holdout updated (paper c0e53fa).
- [DONE] Paper: sec. "What the Proper Motions Add" + fig:holdout (paper_figs/r12_holdout.py), paper 42aa4b9.
- [DONE] Paper: IMBH mass 2.0e4 filled (b25e6ba); error bars NN kept under \ps until the uncertainty method exists.
- [ ] Relative-PM scoring of an excluded set (centring at the fitted weights) for the exclude-and-check test.
- [DONE] relB6 / relC6 evaluated. **Decision (user 2026-11-19): addback (prod1) is production**; relative is a check.
  Paper sec. 4 HST treatment: resolve the relative-mode \ps accordingly.
  relC6 (relative HST, no rotation rows) done 11-19 01:12 local, 4 vp rounds, 33.4 h. On prod1's footing
  (eval_weights, $W/relprod): MUSE 524 / HST-addback 13 179 / LVM 1694 / Gaia 1502 (prod1 557 / 10 994 / 1655 /
  1483). HST anisotropy as prod1; rotation too fast (HST muT 8.0 vs 6.9 at 260", Gaia 7.9 -> 2.7 vs 5.8 -> 1.8) and
  Gaia more radial (0.86 -> 0.97): relative HST leaves the rotation free. `figs/relC6_vs_prod1.png`.
  relB6 (relative HST + 10 rotation rows, pass0 normalisation) done 11-19 04:10 local, 5 rounds, 37.5 h: weights
  within 0.09% (L1) of relC6, prod1-footing sets 524 / 13 162 / 1694 / 1502, same profiles to 0.01
  (`figs/relB6_vs_prod1.png`). The rotation rows do not bind: errors 0.56-1.1 km/s per ring, chi2 12.3 for 10 rows
  at the relative solution, which already rotates ~1 km/s faster than the absolute HST means. Addback vs relative =
  how much to trust the absolute HST mean motions (user decision; paper sec. 4).
- [ ] Open border cells in the 2D design matrix (needed by every per-star option).

### 2026-10-14 code audit (`AUDIT_2026-10-14.md`)

- [DONE 2026-10-30, branch `audit-2026-10-14-fixes`] V1-V6, V8, V9 applied
  with regression tests. V1 used exact bivariate-CDF cell masses instead of the
  proposed sub-cell subdivision.
- [DONE 2026-11-01] Re-fitted every omegaCen dataset on `329c142` with the
  production grids pinned (HST K=23, Gaia K=17, Ziliotto K=19, Bellini and
  Scalco K=13; post-audit profiles would pick smaller grids). HST now solves
  1415/1415 bins (was 1407): V2 confirmed, the old code crashes on a bin with
  one off-grid star; 24 stars dropped in 23 bins. Sigma vs the old maps:
  +1.3 to +5.3% median (cell-mass correction, as predicted), geometry files
  identical except Gaia v1, which was re-binned by uncommitted notebook changes
  (AvdM10 centre, non-empty-cell binning). `NGC5139_production_input_xeast`
  re-assembled and passes both frame checks. Not refreshed: the relative-PM
  pack (`hst_relative` not re-fitted). HST needs `n_jobs=4` on the laptop:
  8 workers went to ~13 GB swap and filled the disk.
- [DONE 2026-10-31] `bins.dat` pixel order matches DYNAMITE's reader
  (x-fastest); the writer now rejects a mis-shaped pixel map.

### 2026-11-01 third audit (all 6 findings fixed, branch `audit-3-fixes`)

- [DONE] Both `run()`s call `jax.clear_caches()`: every fit compiled afresh
  and JAX kept it, +30-40 MB per bin (measured on the HST grid: 452 -> 686 MB
  over 8 bins; flat at 210-260 MB with the fix). This is what took HST with
  8 workers into ~13 GB swap. The heaviest slow test now peaks at 303 MB
  (was 10 GB). Cost: some compiled helpers are rebuilt per fit, +5% wall
  time on 2D HST-size fits, +18% on short 1D fits (measured, 6 bins each).
- [DONE] `fit_all_bins_2d(checkpoint_dir=...)`: each finished bin is saved
  atomically and a re-run resumes; failed bins are retried; checkpoints for
  other data/settings raise. (1D `fit_all_bins` has none; MUSE takes 10 min.)
- [DONE] `match_grid`: the cell-mass correction now runs on the fitted grid
  before summing (it added h_out^2/6 after summing). `compute_summary` on
  those output-grid cell masses still reads sigma^2 high by h_out^2/12
  (documented in `docs/examples.md`; `match_grid` is off in production).
- [DONE] `fit_all_bins_2d` counts bins skipped for too few on-grid stars as
  below `min_stars`, not "failed".
- [DONE] `write_dynamite_kinematics_2d` floor arguments removed (always
  ignored: `fit_all_bins_2d` clips first). `n_stars` documented as the kept
  count in both solvers.

### 2026-10-30 second full audit (all 15 findings fixed, same branch)

- [DONE] 1D `fit_all_bins` isolates failing bins (`failure_log_path`);
  `min_stars` re-checked after off-grid stars are dropped (1D and 2D); 2D
  `run()` invalidates `clipped_samples`; a dead `n_jobs` worker no longer
  loses the run.
- [DONE] `cdf_percentile` interpolates against cell edges: every percentile
  (`v_median`, `iqr`, `v_asymmetry`, percentile summary) was h/2 low.
- [DONE] `gauss_hermite_fit` and `measure_proxy_to_gh` use cell masses, not
  centre densities (`sigma_gh` was +2.5% at h/sigma = 0.78).
- [DONE] `recommend_grid_2d` returns `width=(w, w)` (crashed `setup_grid`)
  and warns below err/h = 1/8, where the h^2/12 sigma correction over-states
  sigma (measured +0.3% at err/h 0.25 to +2.6% at 0.05; HST sits at 0.23).
- [DONE] 2D `from_data`: gaussian_mle per axis and 5th/95th-percentile
  sigma range, as in 1D. Calibration guards: `calibrate` requires the
  `gaussian` truth; `coverage_floor` rejects 0 and warns below 10; 1D
  `n_bins`/`matched_grid` floor at 5.
- [DONE 2026-10-31] Slow gate red on `main`
  (`test_per_cell_losvd_coverage_2d[anisotropic-hst_faint-gaussian_core]`,
  one cell at 0.28): fixed by the cell-mass correction. Full slow suite on
  `329c142`, per file: no failures; 11 2D xpasses (stale xfail markers, not
  yet removed).
- [ ] Laptop RAM: `test_coverage_over_mock_realisations[gaussian_core]` alone
  peaks at ~10 GB, and the full `-m slow` suite in one process grew to 32 GB.
  Run slow tests one file (or one test) per process on the laptop.
- [DONE 2026-10-31] `PROXY_TO_GH` re-measured (reproduced the stored values
  exactly on pre-audit code at `sigma=OMEGACAT.sigma_max`; both ratios moved
  ~1%). `HST_MEASURED`/`GAIA_OUTER_MEASURED` need nothing: they were measured
  per axis by notebook replay, not with `from_data`.
- [DONE 2026-10-31] `bins.dat` pixel order checked against DYNAMITE: the
  Fortran pixel index is `ix + iy*nx` (x fastest), matching its Python
  writer/reader. The writer now rejects a `pixel_bin_ids` map that is not
  `(ny, nx)` / `nx*ny`.
- [DONE 2026-10-31] 2D coverage case `anisotropic-hst_faint-gaussian_core`
  (0.28 < 0.30) was a real bias, not chance: fitted cell masses were h^2/6
  too concentrated vs the truth's cell masses. Fixed by the cell-mass
  correction in `clip_uncertainties` (docs/cell-mass-correction.md); the case
  and all other per-cell/per-bin coverage gates now pass.
- [ ] Optional: make the cell correction's strength depend on err/h, to
  remove the small overshoot when errors are far below a cell (Ziliotto
  +1.6% on one axis).

### 2026-09-01 profile audit and verification campaign

**Shape (h3/h4) policy is now settled per dataset** --
`docs/shape-policy-decisions.md`, resting on the Fisher analysis in
`docs/shape-information-limits.md`:

- **MUSE: h3/h4 not measured. ACCEPTED, not deferred** (Peter, 2026-09-01):
  bigger spatial bins are declined, spatial resolution is worth more. Do not
  open further tuning items against MUSE shape recovery -- no grid, prior or
  `SIGMA3_RATE` change closes a ~10x information deficit.
- **Gaia: `cell_per_sigma = 0.85` CONFIRMED** by re-anchor after the
  `err_cut` fix; flat across cps 0.70-1.15 because errors dominate
  (`err/sigma = 1.22`). `cps = 1.00` is an equally valid, 1.4x cheaper option.
  Shape work out of reach by ~2 orders of magnitude.
- **HST: the one dataset that can do shape work** (`err/sigma = 0.131`).
  Occupancy scan in progress, `scratchpad/run_hst_shape.py`.

**Convention trap, recorded because it already caused one error:** the field
quotes h3/h4 (van der Marel & Franx), `compute_summary` reports standardised
cumulants, and `gamma1 = 6.93*h3`, `gamma2 = 19.6*h4`. Always say which.


Status of the six items carried out of the data-driven tuning session. See
`docs/handoff-2d-tilt-recovery.md` (2026-09-01 afternoon section) for the
measurements behind each.

- **[RESOLVED 2026-09-01] MUSE 1D recovery curve.** PASSES on `v_mean` and
  `sigma` at every one of 18 sweep cells, both dispersion ends, CI/CR 0.98 and
  1.12. Shape metrics fail, and the reason is now understood analytically
  rather than asserted: at `err/sigma = 0.386` and 152 stars/bin the smallest
  3-sigma-detectable skewness is 0.73, so MUSE's own test truth (0.454) is a
  **1.85 sigma signal**. See `docs/shape-information-limits.md`. The earlier
  "flat in ivar = prior shrinkage" reading in this entry was wrong twice over:
  part of the kurtosis bias was an estimator bug (fixed, `b734de6`), and the
  ivar sweep spanned only sqrt(2) in signal-to-noise, entirely inside the
  regime where any sensible prior dominates. Original scope: `OMEGACAT_MEASURED` had its grid
  derived (22 bins, 152 stars/bin) but no simulation verification at all.
  Sweeping ivar around the operating point at both dispersion ends
  (0.355 at `sigma_max`, 1.145 at `sigma_min`), 3 truths, 30 realisations:
  `scratchpad/run_muse_recovery.py`.

- **[RESOLVED 2026-09-01] HST cps x n_stars sweep** (`scratchpad/run_cps_sweep.py`).
  Crosses two items onto one set of fits:
  - is HST calibrated at its 174-star minimum bin on the ADOPTED grid? The
    earlier min-occupancy run used cps=0.85 / K=19, since rejected.
  - re-anchor `_CPS_ANCHORS`' HST entry, which was measured with mock errors
    2.5x too broad (see below). Over-broad errors inflate the intervals
    `rms_z` divides by, so 0.58 may be too coarse -- the unsafe direction.

  Note the adopted HST grid is **K=25** (0.68 stars/cell at 426), not the
  K=27 quoted in the 2026-09-01 morning handoff.

- **[QUEUED] Gaia re-anchor.** Same script, same reason: its entry (0.85) was
  measured with errors collapsed onto a spike. Its error points the safe way
  (real errors are larger, inflating intervals), so 0.85 is more likely
  conservative than optimistic, but it is not yet earned.

- **[RESOLVED 2026-09-01] `err_cut` mismatch.** Was filed as a
  notebook-vs-profile disagreement; it was worse. `draw_errors` back-derived
  its log-normal width from `err_cut` assuming the cut sits at p95, and that
  failed in both measured profiles and in opposite directions -- Gaia's cut
  (7.81) sat BELOW its own median (8.60) and collapsed 65% of every mock's
  errors onto the cut; HST's cut is real but sits at ~p100, over-broadening
  the tail 2.5x. `err_log_sigma` is now an explicit field, guarded at
  construction, and measured by `from_data` (anchored on p95/median, not
  `std(log)`, which fits the body and understates the tail).

- **[RESOLVED 2026-09-01, no action] HST minor-axis mean-velocity excess.**
  Not an anomaly. A linear-gradient fit to the 1415 bin means gives
  `dm1/dy = +0.0296` and `dm2/dx = -0.0302` km/s/arcsec -- equal magnitude,
  orthogonal, i.e. a pure curl with the divergence 10x smaller. The notebook
  re-adds rotation from the 1D TANGENTIAL rotation curve, and a tangential
  field has equal RMS in any two orthogonal Cartesian components by
  construction, so `ptp2 ~= ptp1` is required. Not edge bins (inner 90%
  unchanged), not a bulk residual (means within 0.15 km/s of zero).
  `rotation_span = 16.7` stands.

- **[DOWNGRADED] Per-axis rather than per-bin resolution.** Real axis ratios
  are 0.894 (HST) and 0.767 (Gaia) median, not the 0.65 assumed -- that came
  from the synthetic test truth, which is more anisotropic than the cluster.
  `sigma_min`, already measured per-component across both axes, sits at or
  below the narrowest principal axis: HST needs NO correction (ratio 1.03),
  Gaia ~0.81 (1.23x finer cells, not 1.54x). Fold into the 2D
  non-Gaussianity work rather than paying for its own campaign; re-express
  `_CPS_ANCHORS` in the same sweep that re-measures them.

- **[NOT STARTED] 2D non-Gaussianity** (skew/kurtosis analogues for HST).
  Recommend standardised cumulants over 2D Gauss-Hermite. **Write the
  discretisation test FIRST** -- higher-moment Sheppard corrections are
  shape-dependent and are deliberately unimplemented in `analysis.py`.

- **[NOT STARTED] Re-run the slow/SBC suite.** Not run since the tuning
  changes. `XLA_FLAGS="--xla_force_host_platform_device_count=4" pytest
  tests/ -v --tb=short -m slow`.

- **[NOT STARTED] `n_stars` was measured, not optimised.** `target_capacity`
  was never swept, so the margin is unknown. The HST sweep above gives the
  occupancy floor, which is the number that decides whether to raise the
  PowerBin target or accept a few prior-dominated bins.

- **[RESOLVED 2026-08-06] 1D `num_samples` raised 1000 -> 3000; 2D sampler
  defaults fixed (`dense_mass=False`, `num_samples=3000`).** On real HST
  proper-motion data (`omegaCen/dynamite_dataprep/hst_veldist.ipynb`), the
  2D solver's inherited-from-1D `dense_mass=True` default (added the same
  day, then reverted) was measured to be actively pathological: NUTS hit
  `max_tree_depth` (1023 steps/sample) on nearly every sample regardless of
  `target_accept_prob`, gave *lower* min ESS (~200-290) than
  `dense_mass=False` (~260-470 at the same `num_samples=1000`) despite
  ~30x more leapfrog steps, and cost ~100s/bin in JIT compile alone on a
  run with ~1400 distinct star-count shapes (~43h projected for a full
  ~1400-bin run). `KinematicSolver2D.run` now defaults to
  `dense_mass=False`, `target_accept_prob=0.95` (0 divergences across 5
  test bins vs. several at 0.8), `num_samples=3000` (default raised from
  1000: roughly triples min ESS for near-identical per-bin wall time,
  since compile time dominates over sampling here). A `max_tree_depth`
  parameter was also added (not present before) so this pathology can be
  capped/diagnosed in the future without re-deriving it from scratch.
  `fit_all_bins_2d` also gained an `n_jobs` parameter (spawned
  `ProcessPoolExecutor`, parallelises across bins since they're
  independent, not across chains) — measured 1.8x wall-time speedup on 12
  real bins with `n_jobs=4` (contended by another job at measurement time,
  likely an underestimate), byte-identical posteriors to sequential at
  matching seeds.

  **Correction + memory fix (2026-09-04).** The "near-identical per-bin
  wall time, since compile time dominates over sampling" claim above does
  not hold at production grid size: measured at K=23, N=426, 500+3000, a
  bin costs 27.5 s cold vs 26.0 s JIT-warm, so compile is ~5% and sampling
  ~95%. `num_samples` is a near-linear knob on run time; 3000 is kept for
  the ESS but is not free. Shape-bucketing star counts to reuse compiles
  is correspondingly not worth it, and neither is caching the per-bin
  `setup_grid` (GMRF build + Cholesky is 1.7 ms against 26 s).

  What *was* costing real time was memory. `fit_all_bins_2d` returned
  solvers holding every draw: at K=23 x 3000 draws that is ~26 MB/bin, so
  the ~1400-bin HST set held ~36 GB in the returned list — the whole
  machine — which is why that run was pinned to `n_jobs=2` and took 4.4 h.
  `_fit_one_bin_2d` now shrinks each solver inside the worker, before it
  crosses the process boundary: drops `matrix`/`Q`/`Q_reg`/`L` and
  `samples["x"]` (`intrinsic_pdf` is a deterministic softmax of it), and
  thins `intrinsic_pdf` 10x to float32 (~0.63 MB/bin, ~0.9 GB total).
  `clip_uncertainties()` still runs on the FULL draws, so DYNAMITE output
  is unchanged; at ~31 leapfrog steps/sample the kept draws are
  near-independent. New `thin` kwarg on `fit_all_bins_2d` (`thin=1` keeps
  every draw, `thin=0` leaves `samples` untouched); guarded by
  `test_fit_all_bins_2d_thins_returned_samples`.

  Separately, 1D's `KinematicSolver.run` default `num_samples` was raised
  1000 -> 3000 on the same "more ESS for ~free wall time" reasoning.
  Unlike the 2D change, this touches an already-SBC/coverage-validated
  regime (`docs/validation.md`), so `test_sbc_calibration` (both priors)
  and `test_per_bin_losvd_coverage` (all three truth shapes) were
  re-run at `num_samples=3000` before adopting it: **5 passed, 3 xfailed
  (pre-existing, unrelated), 0 failures** — the calibration holds at the
  new sample count. `tests/test_calibration.py`'s `NUM_SAMPLES` constant
  was updated to match (that file's own comment requires it track
  `KinematicSolver.run`'s default, or SBC validates a configuration nobody
  runs).

  **Still open:** the 2D solver has no equivalent SBC campaign to 1D's
  (`test_sbc_calibration_2d`/`test_coverage_2d.py` exist but are a
  different, smaller check) — the `dense_mass=False`/`tap=0.95`/
  `num_samples=3000` combination is measured-good on real data (ESS,
  divergences, wall time) but not formally SBC-validated the way 1D's
  regularisation choice was. Treat it as strong evidence, not the same
  tier of validation as 1D's.

- **[RESOLVED 2026-08-04] The prior was never the problem — the sampler was.**
  Every SBC failure was low ESS on `sigma3`: a funnel, where the deviation
  scale approaching zero narrows the posterior into a neck that a step size
  adapted on the funnel's mouth cannot traverse. Tightening the prior made SBC
  pass by *deleting* that geometry — and the geometry is where the shape
  information lives, so every tightening step cost h3/h4 and per-bin coverage.

  Raising `target_accept_prob` from NumPyro's 0.8 to 0.95 keeps the geometry
  and samples it properly. At `SIGMA3_RATE=0.35`, n_sims=100: 0.8 → 17%
  failures (p5 ESS 50), 0.95 → 1/100 (p5 ESS 217). Extra warmup does not
  substitute — 1500 warmup at 0.8 still failed, so the step size is the
  binding constraint. Cost is ~2x wall time, no warmup change.

  **Adopted: `SIGMA3_RATE=0.35`, `target_accept_prob=0.95` (new default in
  `KinematicSolver.run`), warmup unchanged at 500.** This dominates every
  alternative considered:

  | config | SBC /100 | per-bin (skew) | h3/h4 mean | cost |
  |---|---|---|---|---|
  | Exp(0.35), tap 0.8 (old) | 17 ✗ | 0.692 | 0.603 | 1x |
  | Exp(5.0), tap 0.8 | 1 ✓ | 0.609 | 0.393 | 1x |
  | Exp(1.0), tap 0.8 | 2 ✓ | 0.680 | 0.570 | 1x |
  | **Exp(0.35), tap 0.95** | **1 ✓** | **0.710** | **0.603** | ~2x |

  Per-bin coverage re-measured at the shipped settings: 0.724 / 0.710 / 0.709
  against nominal 0.68, no informative bin below the 0.30 floor.
  **Do not lower `target_accept_prob` to 0.8**; it reintroduces the failures.

  Two further sampler defaults changed with it, both measured. `dense_mass`
  is now True: the `d3` components are correlated through the cumulative sum
  and the null-space projection, and switching from diagonal takes min ESS on
  `intrinsic_pdf` from 119 to 1188 and max r_hat from **1.0161 to 1.0015**, in
  *less* wall time. That r_hat is above the usual 1.01 threshold, so the
  configuration this branch was about to ship was marginally non-converged.
  `num_chains` is now 4, because with one chain there is no r_hat and nothing
  could have reported that. All three settings are exported constants that the
  SBC harness imports, after it was found testing `target_accept_prob=0.8`
  while the solver shipped 0.95.

- **[P1] Moments are lossy — check per-bin coverage.** Tightening `SIGMA3_RATE`
  1.0 → 5.0 left *every* moment metric flat (coverage, efficiency, bias on
  v_mean and sigma) while per-bin LOSVD coverage fell 0.680 → 0.609. Per-bin is
  the artifact DYNAMITE chi-squares, so it is the one that matters when they
  disagree. Guarded by `test_per_bin_losvd_coverage`; interpretation guide in
  `docs/validation.md`.

- **[P1] The test suite cannot see float32 bugs.** `tests/conftest.py` enables
  JAX x64 for the whole suite, but `KinematicSolver` runs in JAX's default
  float32. Any numerical fragility in the production dtype is therefore
  invisible to every test by default — which is exactly how the design-matrix
  cancellation bug (fixed 2026-08-04, see Completed) survived. The x64 default
  is there for good reasons (chained cumsum/QR precision), so the fix is not
  to remove it but to run the numerically sensitive tests in both regimes.
  `test_design_matrix_is_strictly_positive_in_float32` shows the pattern:
  wrap the call in `jax.enable_x64(False)`.

- **[P2] Real ω Cen data.** Once the above is settled, move to real data — it
  will inform tuning far better than the mock harness can. The harness truths
  at σ=30 and σ=42 are outside ω Cen's 9–21 range, so further tuning against
  it has limited value.

- **[P1] 2D solver: the harness was never calibrated to the PM observing
  regime, and its failures were mostly that.** Added the 2D analogues of the
  1D correctness gates (`tests/test_coverage_2d.py`: moment coverage +
  per-cell LOSVD coverage, alongside the pre-existing
  `test_sbc_calibration_2d`).

  **One real bug fixed:** `model_2d`'s `smoothness_sigma ~ HalfNormal(0.1)`
  was drastically too tight at any star count — the posterior wanted ≈3.3 but
  the prior forced it to ≈0.84, giving a near-uniform fit (isotropic truth
  σ=6 recovered as ~9.0, against 11.5 for a perfectly uniform grid). Widened
  to `HalfNormal(3.0)`.

  **Retracted root cause.** An earlier entry here blamed the absence of a
  Sørbye-Rue rescale in `build_gmrf_precision`. Measured directly on the
  6-dimensional quadratic projection that the rescale actually uses, the
  constant drifts about −12% from K=9 to K=21 (2.311 → 2.028). That still
  cannot explain a σ bias that *tripled* over the same range, so the
  retraction stands — real but not the driver.

  Note the first figure recorded here was ~6% (SR scale 1.777 → 1.670 over
  K=10→20). That was computed by projecting out only the *constant* vector, a
  1-dimensional null space, and understated the drift by about half. The
  conclusion was unaffected, but do not re-cite the 6% number.

  **Actual driver: `N_STARS`.** The harness used 150 stars/bin — the *LOS*
  `OMEGACAT` number — copied into 2D without checking. PM catalogues go ~6 mag
  deeper than the spectroscopy (faint limit 24 vs 18), so the science target
  is 250–500 stars/bin in the inner region and up to ~2000 in the outer
  (Gaia) region. Sweeping N at K=10, isotropic σ=6:

  | N_stars | stars/cell | σ bias | tail mass vs truth |
  |---|---|---|---|
  | 150 | 1.5 | +0.369 | 4.3× |
  | 500 | 5.0 | +0.046 | 2.8× |
  | 1500 | 15.0 | −0.033 | 2.0× |
  | 5000 | 50.0 | −0.094 | 1.5× |

  The dispersion bias is negligible by N=500, i.e. across the whole science
  range. Prior scale ∈ {3,5,10} and `target_accept_prob` ∈ {0.8,0.95} were
  also swept and had **no effect** — do not re-tune those.

  Far-field leak into the grid corners is real and persists (tail mass 1.5–2×
  truth even at N=5000) but is second-order once the data pins the bulk.
  Truncating at 3σ is not the fix: it biases σ *low* by −0.3 at every N,
  because it removes genuine mass along with leaked mass — the same trade 1D
  found with `n_sigma_truncate`.

  **DYNAMITE 2D output format: it exists.** Previously listed here as
  deferred/undecided, so `veldist2d` risked producing an output with no
  consumer. It has one. DYNAMITE PR #442 "2d histograms" (merged 2026-06-03,
  commit `9ccc416`) adds `ProperMotions` and `Histogram2D` to
  `dynamite/kinematics.py`. **On `main`, NOT in any tagged release** —
  `v5.0.0` (2026-01-14) predates it, so pin to a commit. An earlier attempt
  (PR #307) was closed unmerged as incomplete.

  Format is a NumPy `.npz` (not ECSV/FITS), keys: `PM_2dhist` and
  `PM_2dhist_sigma`, both `(n_apertures, n_bins[0], n_bins[1])`, plus
  `binID_dynamite`, `nstarbin`, `vxrange`, `vyrange`, `xbin`, `ybin`. The
  conventional `aperture.dat`/`bins.dat` pair is unchanged — only the velocity
  data moved to `.npz`. Three conventions line up with what we already emit:

  - values are **probability mass normalised to 1 per spatial bin** — exactly
    `intrinsic_pdf`'s convention, no density conversion needed;
  - the grid is **uniform and symmetric about zero**,
    `linspace(-vxrange, vxrange, n_bins+1)` — matches `setup_grid_2d(center=(0,0))`;
  - the chi² **flattens K×K to K² and treats each cell as an independent
    Gaussian** via the same NNLS path as 1D `BayesLOSVD`
    (`weight_solvers.py::construct_nnls_matrix_and_rhs`). So per-cell coverage
    is the gating artifact for 2D, for the same reason per-bin coverage is in
    1D.

  Constraints and hazards:
  - **Bin counts must be ODD** (`set_default_hist_bins` raises `ValueError`
    otherwise). Any even-K measurement is unshippable — the first pass of the
    star-count sweep used K ∈ {8,10,12} and had to be discarded.
  - DYNAMITE allows **rectangular** grids (its dev config uses 15×11);
    `setup_grid_2d` takes a scalar `n_bins` and only builds square K×K.
  - Passing `hist_width`/`hist_center`/`hist_bins` in the config **raises** —
    "2d histogram metadata is always determined by the data!" — yet the
    checked-in `dev_tests/user_test_config_ml_with_pm.yaml` still supplies
    them, so upstream fixtures are stale and this feature is not yet
    test-covered. Expect the interface to move before release.
  - `chi2_kinmap` is hardcoded to `GaussHermite` and returns NaN for
    `ProperMotions`; no tutorial notebook covers PM (all 8 in
    `docs/tutorial_notebooks/` are 1D).

- **[P1] 2D harness bug: sigma was scored against the wrong truth.** The
  star-count sweep compared posterior sigma — computed from **cell centres** of
  a K×K histogram — against the **continuous** true sigma. Binning inflates the
  second moment by ~h²/12 (Sheppard), which at K=9 over a 119 km/s grid is a
  fixed +0.5 km/s offset on sigma=17. At `hst_bright` (err/sigma=0.014) the
  posterior interval is only ~sigma/sqrt(2N) ≈ 0.76 km/s, so that offset alone
  collapses coverage to 0.04–0.24 while `mean_x`/`mean_y` stay fine at
  0.68–0.80 — the signature of a discretisation offset, not a model defect.
  Fair comparison is against the **discretised** truth (true probability mass
  per cell, moments at cell centres), which is also exactly what DYNAMITE
  chi-squares. Sweep now scores both and reports them separately. If the
  continuous sigma is wanted for science, it needs an explicit Sheppard
  correction in post-processing — that is a real, separate deliverable.

  **Resolution (2026-08-05):** The profiling/calibration gap that was "what is
  actually open" is resolved. `calibration2d.py` provides three calibrated PM
  observing profiles (HST_BRIGHT, HST_FAINT, GAIA_OUTER) with grid width and
  bin count derived from the oMEGaCat measurement regime. A cell_per_sigma
  sweep (K ∈ {9,11,13,15,17,19}, n=25, both HST regimes, both truths, under
  the gaussian_core prior) established cell_per_sigma=0.47 (K=15, 225 cells,
  1.8 stars/cell) as the effective limit — finer grids break on anisotropic
  truths at N=400. The default was set at that value. The GMRF-era discovery
  that 2D is the easier per-bin problem (larger N, comparable err/sigma) was
  confirmed.

  **Mean_y offset — checked (2026-08-05), not real.** The cell_per_sigma sweep
  showed a +0.14 to +0.22 km/s mean_y bias at hst_bright with mean_x staying
  small, and it looked reproducible: a from-scratch re-run at a second seed
  epoch (20260901) landed on the same sign and magnitude (+0.22 across
  K=9/15/19). That re-run's data generator turned out to have a real bug —
  `rng.normal(0, err[:, None])` with no `size` argument broadcasts to shape
  `(n, 1)`, silently adding the *same* noise draw to both PM components of a
  star instead of independent per-axis noise (the shipped test suite,
  `tests/test_coverage_2d.py`, does not have this bug — it draws `err_x`/
  `err_y` separately). A controlled A/B at a third, independent seed (90000)
  — buggy correlated-noise data vs. correct independent-axis noise, same
  solver — gave the *same* small-and-insignificant result under both
  conditions: mean_y bias +0.05 to +0.07 km/s, mean_x bias -0.21 to -0.22 km/s,
  both well inside the ~0.17-0.23 km/s per-batch noise floor set by sampling
  only n_real=20-25 realisations of 400 stars each (SE ~ sigma/sqrt(N)/
  sqrt(n_real)). Landing on the same axis with similar sign in the first two
  batches was coincidence, not a reproducible model defect — the bug does not
  explain it either, since the A/B comparison shows it makes no difference.
  No further action needed.

  **Still open:**
  - Sheppard correction if reporting continuous σ (not needed for DYNAMITE
    output, which chi-squares per-cell mass, not cell-centre moments).

- **[P1] 2D solver: `target_accept_prob`/`dense_mass` ported from 1D without
  re-validating on 2D.** (2026-08-06.) `KinematicSolver2D.run` previously
  hardcoded NumPyro's defaults (`target_accept_prob=0.8`, diagonal mass
  matrix) with no way to override them — unlike 1D, which found `tap=0.8`
  gave 17% SBC failures at `SIGMA3_RATE=0.35` from a funnel in the
  smoothness-deviation scale (`docs/validation.md`). Added
  `target_accept_prob=0.95`, `dense_mass=True` as new parameters/defaults
  on `KinematicSolver2D.run`, on the expectation that the 2D
  `gaussian_core` prior has the same funnel-prone structure, **not on 2D-
  specific measurement** — no SBC/coverage re-run at this setting has been
  done yet. `test_sbc_calibration_2d`/`test_coverage_2d` now exercise this
  default; re-run them and confirm they still pass (or improve) before
  treating this as settled the way the 1D case is.

- **[RESOLVED 2026-08-11] Branch `validation-and-binning`: Gaussian MLE baseline,
  GH fitting, data-driven observing profiles, recovery-curve sweep and an
  information-content floor.** What shipped: `veldist.baseline.gaussian_mle`
  (the two-parameter exact-optimum comparison point, see `docs/validation.md`
  "Comparison against a Gaussian MLE baseline"); Gauss-Hermite `h3`/`h4`
  fitting in `analysis.py` (`gauss_hermite_fit`); `ObservingProfile.from_data`
  in `calibration.py`, fitting a profile's grid and error distribution
  directly from a real catalogue instead of by hand; the `recovery_curve`
  sweep and `RecoveryCurve` in `calibration.py`; the measured
  `PROXY_TO_GH` percentile-to-Gauss-Hermite mapping; information-content
  binning helpers in `binning.py` (`make_ivar_sn_func`, matching the
  `sum_i 1/(sigma^2+err_i^2)` definition used everywhere else); and a
  `min_ivar` floor parameter on `fit_all_bins` so low-information bins can be
  skipped the same way `min_stars` already does.

  Merged to main in 21 commits. See `docs/validation.md` for the full results:
  veldist matches the exact Gaussian MLE optimum to 0.999±0.003 on v_mean and
  1.016±0.005 on sigma; ties on all nine truths for first two moments (18/18
  cells, max |t|=1.41); wins decisively on shape (TV distance 0.0712 vs 0.2168,
  t=31.8 on bimodal LOSVD). Recovery campaign: both v_mean and sigma calibrate
  at ivar down to 0.1; real oMEGACat bins at ivar 0.39 are well within
  calibrated range.

- **[RESOLVED 2026-08-11] Recovery-curve campaign complete.** 1920 NUTS fits
  across 6 ivar values (0.1–3.2), 2 dispersions (19.04, 13.37 km/s), 4 truth
  shapes, 40 realisations each. Both `v_mean` and `sigma` calibrate at every
  information content down to ivar 0.1 (pinned bottom; the true threshold may
  be lower). Real oMEGACat bins at ivar 0.39 are comfortably within the
  calibrated range. See `docs/validation.md` "Recovery-curve results".
  The coverage-gate defect that made earlier runs report sigma as
  uncalibrated (fixed `min_coverage=0.60` → binomial band at `n_real`) was
  corrected mid-campaign without re-running MCMC, since the 192 rows were
  already on disk.

- **[RESOLVED 2026-08-11] Real `ObservingProfile` measured from oMEGACat.** Fitted via
  `ObservingProfile.from_data` on the real oMEGACat line-of-sight catalogue
  (24,925 stars after quality cuts, out of 717,934 rows). Fixture committed
  at `tests/data/omegacat_profile.json`. See `docs/validation.md` "The
  measured observing profile" for the full comparison against the hand-typed
  `OMEGACAT` constant.

  **Outstanding decision:** whether to update the `OMEGACAT` constant in
  `src/veldist/calibration.py` to these measured values. Not done as part of
  this task, since every result currently in `docs/validation.md` was
  computed under the hand-typed values and changing the constant would
  silently invalidate them and alter the velocity grid used by the existing
  calibration tests. Left for the project owner to decide.

## Ruled out by measurement — do not re-raise

- **Mode-order split scale — measured, does not work.** (2026-08-04, prior
  predictive, n=20k draws, script
  `docs/superpowers/specs/2026-08-04-split-scale-measurement.py`.) The idea was
  two `sigma3` parameters: loose on the low-order deviation modes that carry
  h3/h4, tight on the high-order modes that are just wiggle. **There is no such
  separation to exploit.** Above a 2-mode split, tightening every higher mode
  to zero changes h3/h4 retention by <2% (1.007 → 1.025) and the degenerate
  draw fraction not at all (0.148 vs 0.150) — all the h3/h4 spread already
  lives in the two lowest modes. But so does the roughness: killing all modes
  above the first four cuts non-degenerate PDF roughness only 3–7% (0.0762 →
  0.0737), while switching the deviation off entirely cuts it 4× (→ 0.0177).
  After softmax, mode order does not partition "shape we want" from "wiggle we
  don't"; both come from the same few smoothest modes. The only knob that does
  anything is the low-mode rate, which is the same knob as `SIGMA3_RATE`
  (Exp(0.15) on the low modes inflates h3 spread 16× and drives degeneracy
  0.15 → 0.28 — the identical loose-prior/degeneracy trade already known).
  The prototype was validated first: it reproduced the published baseline
  (h3 retention 0.125, h4 0.028) before measuring anything new.
  **This is the second hypothesis killed by the same fact** — softmax mixes
  what the log-density basis separates (the first was `rw_order`). Treat the
  whole "reparameterise the prior to free h3/h4" direction as exhausted.

## Open, previously misfiled as resolved

These sat under "Resolved by the validation campaign" but were never resolved:
the SBC regression (now re-measured and worse, promoted to Now above), the
heavy-tailed kurtosis coverage item, the efficiency check, and the 2D §3.5
items. Campaign **Task 6 ("Put SBC in the loop") was never executed** — which
is why the adopted default shipped without its gate being re-measured.

## Resolved by the validation campaign

**Validation campaign plan:** `docs/superpowers/plans/2026-08-03-validation-campaign.md`
(8 tasks: penalty order RW3/4/5, per-bin LOSVD calibration, map-level bias,
SBC in the loop, sigma=7 diagnosis, decision at n_real=100).

- **[P0] Regularisation adopted:** `Exp(0.35)` (`SIGMA3_RATE=0.35`), `rw_order=3`.
  41/45 in-band at σ=22 (n_real=100). Set as default.
  `docs/superpowers/specs/2026-08-03-regularisation-decision.md`.
  ⚠️ **Adopted on coverage evidence only — it fails SBC at 20%. See the P0
  item under Now; treat this default as provisional.**

- **Penalty order hypothesis ruled out.** Orders 4 and 5 do not free h3/h4
  moments — the softmax nonlinearity decouples the log-density polynomial null
  space from PDF moments. Documented in the measurements doc and the xfail
  markers on `test_penalty_order_controls_which_moments_are_free`.

- **Map-level bias measured.** skew_normal_h3 skewness shows 21.4σ bias over
  200 bins at the current prior. New test `test_map_level_bias_is_small_against_the_map_uncertainty`
  marked `xfail(21.4σ)`.

- **σ=7 collapsed diagnosed.** The empty grid is the dominant cause, not err/σ.
  Matched-grid fitting is the recommended remedy.
  `docs/superpowers/plans/2026-08-03-narrow-dispersion-diagnosis.md`.

- **[P0] The sigma=7 bins fail at every prior strength**
  Corrected-profile sweep, n_real=25, four Exponential rates from 2.303 to
  0.20 (a 12x span in prior scale):

  | sigma | in-band /45 | catastrophic | h3/h4 in-band /6 |
  |---|---|---|---|
  | 22 | 33 → 40 | 7 → 1 | 1 → 4 |
  | **7** | **22 → 23** | **16 → 11** | **0 → 0** |

  At sigma=22 loosening helps steadily. At sigma=7 nothing moves: every h3/h4
  entry stays 0.00–0.36, and in-band goes 22→23 out of 45. Efficiency is ~1
  throughout (0.91–0.93 on the mean, 1.08–1.23 on sigma), so this is not an
  information-loss problem — the posterior is confidently wrong, not noisy.
  Two candidate causes with different remedies: only 30% of the shared grid
  carries mass at sigma=7, and err/sigma is 0.36 there versus 0.11 at
  sigma=22 (the dwarf-spheroidal regime, per Amorisco & Evans 2012).
  **Task 7 of the campaign separates them before any regularisation is
  adopted** — if it is the grid, the remedy is per-bin fitting with
  aggregation onto the shared output grid; if it is err/sigma, there is no
  remedy and the map must be reported with the limitation stated.

- **[P0] SBC regression from the RW3 scaling fix** — **STILL OPEN, re-measured
  and worse (6/30). Promoted to the Now section above; kept here for the
  diagnosis history.** (`tests/test_calibration.py`)
  `test_sbc_calibration[gaussian_core]` passes on `main` and **fails on
  `fix/rw3-deviation-scaling`**: 2/30 simulations fail (NaN posterior, sampler
  exception, or inadequate ESS) against a 2% budget. The implementation plan's
  test matrix did not include SBC, so this was not caught.
  The `main` pass was vacuous — with the deviation inert, `sigma3` did not
  affect the simulated data, so its posterior reproduced its prior and ranks
  were uniform by construction. This is the first informative run of the test.
  Likely cause is the `Exponential` PC prior's upper tail: prior-predictive
  draws reach `|skewness|` p99 = 12.2 with `sigma3` ~3–4, saturating the
  softmax into near-delta functions. `SIGMA3_RATE` was pinned on
  `|excess kurtosis|` p90 alone, which is blind to that tail.
  **Blocks calling this prior science-ready.** Numbers in
  `docs/superpowers/plans/2026-08-03-rw3-measurements.md`.

- **[P2] Efficiency check against the statistical optimum** — **OPEN, never done.**
  Amorisco & Evans (2012) §3.3 show unbinned ML attains StD(μ) = 1/√N and
  StD(σ) = 1/√(2N), while *binned* Gauss-Hermite does not reach the latter —
  binning costs precision even in the second moment, before any higher-moment
  question. Their unbinned gain over binned GH is ≈2 on h4 at N=800 and larger
  on h3, quoted as a lower bound (measured with zero uncertainty and uniform
  membership). veldist is unbinned in velocity with exact per-star errors, so
  it should inherit this. Measuring our StD(σ) against 1/√(2N) is a cheap,
  sharp test of whether the implementation extracts what the data contain.

- **[P0] External baseline on N — another group's results, not a hard limit**
  Amorisco & Evans (2012, MNRAS 424, 1899): "extremely difficult to measure
  reliably the shape of any velocity distribution with a sample size
  significantly smaller than N = 200". Sanders & Evans (2020, MNRAS 499,
  5806): negative excess kurtosis needs ~200 stars, positive needs ≳2000.
  On the error floor, an earlier note here was too pessimistic: SE20 find
  sign determination generally needs ≲2 km/s, but **negative excess kurtosis
  remains detectable to ~5 km/s**. Scaled to ω Cen's σ ≈ 9–21 (their tests are
  for σ ≈ 11), oMEGACat's 2–3 km/s is comfortably inside the achievable regime
  for our dominant signal. Full detail and corrections in
  `docs/superpowers/specs/2026-08-03-discrete-losvd-literature.md`.
  **Treat these as calibration of what has been achieved, not as proven
  bounds.** Neither paper derives a Cramér-Rao bound; both report what their
  own per-bin maximum-likelihood estimators delivered, and both report
  *significant detection* thresholds, which is a stricter question than
  posterior calibration. Neither pools information across spatial bins.
  They do explain our coverage table as expected rather than anomalous:
  student_t (h4>0) 0.000 at N=150 is 13x short of their required sample.
  **The sharp version:** Sanders & Evans note the uncertainty on h3/h4 for
  small samples is ≈ (2N)^(−1/2). Against our targets h3 ≈ 0.066, h4 ≈ 0.051
  that gives, per bin: N=150 → 1.1σ/0.9σ, N=200 → 1.3σ/1.0σ, N=250 →
  1.5σ/1.1σ, N=2000 → 4.2σ/3.2σ. So a per-bin h3 is a **~1σ measurement at
  any affordable N**, and 150 → 200 buys 15% in significance, not a
  qualitative change. A correctly calibrated posterior should be returning
  h3 ≈ 0.07 ± 0.06 per bin; ours returns far tighter, centred near zero.
  **Near-term stance: target N=200 per bin.** Matches the published baseline,
  and is cheap — 30k spectra still gives ~150 Voronoi bins across r_h, far
  more than the 27 apertures of van de Ven et al. A calibrated 1σ-per-bin
  result is a respectable product because ~150–200 bins constrain the *map*
  far better than any bin constrains itself; see the hierarchical item below.
  See `docs/superpowers/specs/2026-08-03-path-forward.md`.

- **[P0] Regularisation strength for our use case** (`generate_gaussian_core_curve`)
  The output stays the nonparametric histogram LOSVD written as DYNAMITE
  `BayesLOSVD` — no parametric model is being adopted for inference. The whole
  problem is therefore setting the deviation prior's strength so the posterior
  is *calibrated* at N=150–200 with err/σ ≈ 0.15.
  Measured diagnosis: a single scalar `sigma3` controls all 40 latent
  dimensions at once, and the low-order modes (which carry h3/h4) and the
  high-order modes (wiggle) need opposite treatment. Loosen enough to free
  h3/h4 and the softmax saturates, breaking SBC; tighten enough to control the
  wiggle and h3/h4 are crushed. Six prior families (Exponential, HalfNormal,
  Gamma ×2, LogNormal ×2) all hit this, so it is not a matter of picking a
  better one-parameter prior.
  Two candidate fixes, both staying nonparametric:
  - **Split the scale by mode order.** Separate penalties for the low-order
    deviation modes and the high-order ones, instead of one `sigma3`. Directly
    targets the measured cause.
  - **Reduce `n_bins`.** At N=150 over 40 bins there are ~3.75 stars per bin;
    20 bins gives 7.5 and halves the dimensionality mismatch at no modelling
    cost. Cheapest thing to try and not yet tested against *coverage*.
  **Sweep done** (12 configs, n_bins × Exponential rate, scored on coverage +
  efficiency; full table in the measurements doc). Established:
  - The current prior is worst or near-worst on every axis at every n_bins:
    26/45 in-band, 11–13 catastrophic entries, ~zero h3/h4 coverage, and the
    worst σ efficiency in its row (2.69× the statistical optimum at n_bins=20,
    4.27× at 40). Nothing recommends keeping it.
  - **Coverage is monotone in looseness and never turns over**, so it cannot
    select an optimum alone. Efficiency and SBC are the binding constraints.
  - **Empty grid dimensions are expensive**: n_bins=40 sits at 4.2–4.3× σ
    efficiency regardless of prior strength — the prior cannot rescue it.
  - Leading candidate `n_bins=20, Exp(0.35)`: 33/45, 5 catastrophic, 1.35× σ
    efficiency. Direction, not a value to adopt — see the caveat below.
  **Two caveats that gate adopting any of it.** (a) The n_bins axis is
  confounded with the empty-bin fraction: the harness grid is a fixed 320 km/s
  against σ=15–42 truths, so at n_bins=20 only ~6 of 20 bins carry mass, and
  "20 beats 40" may be reading "fewer empty dimensions". (b) The efficiency
  numbers are the std of 25 medians and so are outlier-sensitive; the n_bins=30
  row is non-monotonic (3.11 → 1.20 → 2.99 → 3.27) in a way that looks like bad
  realisations, not physics. Re-measure with a robust scatter and keep the
  per-realisation medians.

- **[P0] Size the velocity grid to the data**
  The current grid is simultaneously too wide and too coarse. At 320 km/s with
  20 bins the resolution is 16 km/s — **6.4× coarser than the 2–3 km/s
  measurement errors** — while only ~29% of bins carry any mass. Both are
  fixed together by sizing to the data.
  DYNAMITE requires one shared velocity grid for all spatial bins, so it must
  hold the σ≈20 km/s central dispersion plus the ~10 km/s rotation span in the
  mean velocity: **160–200 km/s wide, 5 km/s bins (2× the measurement error;
  finer is unrecoverable since errors convolve it away) → 32–40 bins.** That is
  3× finer velocity resolution *and* a higher informative fraction than the
  current setup. Outer bins at σ≈9 will still only use ~45% of the grid — with
  a factor-2.2 dispersion range some emptiness is structural.
  This likely also explains `n_sigma_truncate`: it was added to suppress
  residual mass in far-edge bins, which is the symptom of a grid this wide.
  Fixing the grid may retire the band-aid.
  **Possible further win:** the DYNAMITE constraint is on the *output*, not the
  inference. veldist could fit each spatial bin on a grid matched to its local
  σ, then aggregate each posterior LOSVD sample onto the shared output grid
  before taking medians and intervals. If the fitted grid is at least as fine as
  the output grid and their edges align, that aggregation is exact — just
  summing mass per sample — so uncertainties propagate correctly. Not yet
  investigated.
  Also check whether the harness truths need rescaling: `gaussian` at σ=30 and
  `bimodal_counter_rotation` at σ=42 are both well outside ω Cen's 9–21 range.

- **[P2] Heavy-tailed kurtosis coverage still open** — **OPEN.** (`PLAN.md` §1.3)
  The RW3 deviation scaling fix improved coverage broadly but did not close it.
  `test_coverage_over_mock_realisations[gaussian_core]` still fails, as it did
  on `main` before the fix — this is not a regression. Both columns below are
  measured; full table in `docs/superpowers/plans/2026-08-03-rw3-measurements.md`.
  - Skew-normal skewness and kurtosis: 0.000 → 0.000, still 0/25. The
    credible intervals never contain the truth, and the finite-sample
    achievable skewness at N=150 is 0.811 vs a true 0.851, so this is not an
    estimator artefact. **This is the sharpest open question** — it is the one
    result the scaling fix was expected to move and did not.
  - Student-t kurtosis: 0.000 → 0.040, still below the 0.30 catastrophic
    floor; tail_weight 0.120 → 0.160. True excess kurtosis 2.82 vs achievable
    1.18 at N=150, so about half this gap is the estimator, not the model.
  - Bimodal kurtosis: 0.000 → 0.320, now above the floor but below the nominal
    band. Bimodal tail_weight went 0.000 → 1.000.
  The earlier claim that this was an "irreducible finite-data limitation" has
  been withdrawn: that diagnosis was made with an inert deviation term
  (SD ~0.0036) that could not respond to any non-Gaussian truth. What replaces
  it is not a new diagnosis — the cause is genuinely not yet known. Note that
  the Gaussian truth's kurtosis coverage was 1.000 both before and after, so
  that row is evidence for nothing in either direction.

- **[P1] 2D solver: §3.5 deferred items** — **OPEN, untouched.** (`PLAN.md` §3.5)
  `KinematicSolver2D` is now feature-complete for "minimally working" per
  the plan's own acceptance criterion (recovering ρ from a tilted bivariate
  Gaussian — done, passing), has its own SBC harness (passing, 6/6
  quantities), and has passed the §3.4 performance gate (see Completed).
  What's left: the explicitly-deferred §3.5 items (PM-axis marginalisation,
  3D, Dynamite 2D output format).

## Considered and closed

- **Parametric near-Gaussian model as the inference model — not adopted.**
  The Sanders & Evans (2020) uniform/Laplace kernel families were proposed as a
  replacement for the nonparametric LOSVD. Rejected: the output path is
  DYNAMITE `BayesLOSVD` (histogram), which the existing writer already
  produces, and converting a parametric posterior into it would either need a
  GH conversion (no closed form — their eq. 5 is only valid to 10% for
  |h4| < 0.01) or project a 4-parameter posterior onto ~40 strongly correlated
  bins that DYNAMITE's χ² would treat as independent.
  **They remain valuable as mock-data generators**, and are already used that
  way: `flat_top_tangential` is their uniform kernel (excess kurtosis −1.00)
  and `rotating_tangential` is the skewed two-piece variant. Their families
  span −0.188 < h4 < 0.145, so they can generate the full expected range.

- **Within-bin rotation gradient faking tangential anisotropy — not a concern.**
  Amorisco & Evans (2012) §2.3 note a velocity gradient across an aperture
  convolves the LOSVD with an arcsine kernel, producing spurious flat-topping
  that reads as negative h4, and that h4 is affected once V_app/σ ≳ 0.7. That
  threshold is far away at our bin sizes. Taking ω Cen's inner rotation
  gradient as ~1 km/s per arcmin (V ≈ 8 km/s at 8′, van de Ven et al.) against
  σ ≈ 15 km/s, and 30k stars over r_h ≈ 4.65′:

  | N/bin | bins | bin radius | ΔV across bin | V_app/σ | margin to 0.7 |
  |---|---|---|---|---|---|
  | 150 | 200 | 20″ | 0.66 km/s | 0.046 | 15× |
  | 250 | 120 | 25″ | 0.85 km/s | 0.059 | 12× |
  | 2000 | 15 | 72″ | 2.40 km/s | 0.166 | 4× |

  Safe by 15× at the operating point, and still 4× at the coarse binning that
  positive-h4 detection would need. Perspective rotation contributes ~0.03 km/s
  across a bin (0.8 km/s over ~20′) and is negligible as a *shape* systematic —
  it remains a correction to the mean velocity field, as van de Ven et al.
  applied, but does not distort the within-bin LOSVD.
  Recorded so this is not re-raised; revisit only if bins ever get much larger.

## Someday (long-term, not active)

- Multiple kinematically distinct tracers: separate design matrices per
  stellar population
- PyPI packaging
- Spatially coherent velocity distribution inference (joint across bins,
  shared smoothness scale-length) — feasibility unclear, revisit once 2D
  solver and export pipeline are both tested and stable
- 3D velocity / 6D phase-space extension, possibly via NIFTy.re (FFT/ICR
  priors, GPU VI). Evaluated 2026-10-16: no gain at 1D/2D. See
  `docs/future-nifty.md`.

## Completed

- Docs pass (2026-08-06): rewrote `theory.md`'s smoothing-prior section for
  `gaussian_core` (previously only documented `rw1`), with a from-scratch
  derivation of the `QQ^T` projection (`docs/fig_projection.py`) rather than
  naming the operation unexplained. Added 2D coverage to `examples.md`
  (`KinematicSolver2D`, `calibration2d`, `fit_all_bins_2d`/`n_jobs`,
  `dynamite2d`), previously undocumented despite being merged. Fixed the
  flagship `fig_deconvolution.py` demo (was unimodal-blending its "shoulder"
  feature into invisibility) and `fig_2d_recovery.py` (had a transposed
  x/y reshape that made a correct recovery look wrong, and used an invented
  error scale ~30x outside any calibrated profile — now uses
  `HST_FAINT.draw_errors()`). Every `docs/fig_*.py` now calls
  `matplotlib.rcdefaults()` so figures don't inherit a developer's personal
  `matplotlibrc`. `fig_kin_maps.py` cut from >20 min to under a minute by
  fixing `n_stars_per_bin` (was forcing a JIT recompile per distinct star
  count across ~40 shapes); redesigned to plot naive-vs-`veldist` sigma bias
  against known ground truth instead of unreliable skew/kurtosis maps.
  `fig_sigma3_rate.py` added to `validation.md` (previously table-only).
  Added explicit naive-estimator comparisons to Examples 1, 2b, and 3, with
  honest reporting where results were mixed rather than a clean win (2D
  single-draw `cov_xx` recovery was worse than the naive sample covariance
  on one draw, within posterior uncertainty — noted in text, not hidden).

- Design-matrix cancellation bug (P0, commit 5cda2cc): `precompute_design_matrix`
  could return *negative* probabilities (to -1.2e-7) for bins ~5-7 sigma from a
  star, where both edge CDFs are ~1e-7 and their float32 difference cancels.
  The negative propagated into `matrix @ intrinsic_pdf`, `log` of it is NaN,
  and NUTS died at initialisation with numpyro's opaque "Unit distribution got
  invalid log_factor parameter". The old `+ 1e-30` guarded exact zeros, a
  different hazard, and was 22 orders of magnitude too small for this one;
  `jnp.clip` covers both. Reachable in production (float32) and invisible to
  the suite (x64) — see the P1 item on the precision gap.


- RW3 deviation scaling fix (P0, `docs/superpowers/plans/2026-08-03-rw3-deviation-scaling.md`):
  Replaced the ad-hoc `(bin_width/span)**2.5` scaling with Sørbye–Rue
  generalised-variance standardisation and replaced `HalfNormal(1.0)` with an
  `Exponential` PC prior. The deviation's marginal SD went from ~0.0036 to
  ~1.0, making non-Gaussian LOSVDs visible to the likelihood. The skewed-
  shoulder recovery test (`test_skewed_shoulder_distribution_recovery`) now
  passes (kurtosis z-score < 3, was 199.82). Coverage improved on nine metrics
  and regressed on none, but remains below nominal for the heavy-tailed and
  skewed truths — see the open item above.

- Gaussian-null-space (RW3) prior (P0, `docs/superpowers/plans/2026-08-03-gaussian-null-space-prior.md`):
  Added `generate_gaussian_core_curve` (free Gaussian core + triple-integrated
  RW projected orthogonal to {1, u, u²}), `model_gaussian_core`, and
  `prior=` selector on `KinematicSolver.run()`. Prior-predictive null-space
  tests, sigma/kurtosis bias tests (all pass), SBC for both priors (pass),
  and coverage parametrised over both priors. Default flipped to
  `prior="gaussian_core"` in commit 4b3bca2. `n_sigma_truncate` is now a
  legacy option needed only with `prior="rw1"`.

- 2D solver: §3.4 performance gate (P1, `PLAN.md` §3.4) — measured directly:
  `K=20`, `N=5000` stars, 500 warmup + 1000 samples, 4 chains, CPU. Wall
  time 87.9 s (< 10 min threshold); min(ESS)/n_samples 3.11 across
  `smoothness_sigma`/`z`/`intrinsic_pdf` (> 0.1 threshold); max(r_hat)
  1.0023 (< 1.01 threshold). **PASS on all three criteria**, no escalation
  (K reduction, `dense_mass`, GPU, Pathfinder, SVI) needed. Full numbers and
  reproduction procedure recorded in `PLAN.md` §3.4 "Gate result (measured)".
- Validation page in docs (P2): `docs/validation.md` — reports 1D/2D SBC,
  1D coverage (incl. the still-open kurtosis xfail), 2D recovery, and the
  §3.4 performance gate result; wired into the docs toctree.
- 2D solver core (P1, `PLAN.md` Part 3): `src/veldist/veldist2d.py` —
  grid, design matrix (box integration + 2×2 Gauss-Legendre for correlated
  covariance), GMRF prior (generative `z ~ N(0,I)` + Cholesky whitening
  transform — confirmed Predictive-compatible on first attempt, no factor-
  based bug like 1D's), `KinematicSolver2D`. Tests: `tests/test_veldist2d.py`
  (fast structural tests + slow tilted/isotropic covariance recovery +
  1D/2D marginal consistency, all passing) and `tests/test_calibration_2d.py`
  (SBC, 6/6 quantities pass, 0/30 failed sims). One finding along the way:
  recovery tests needed `n_stars=2000` rather than the plan's suggested
  200–400 — at smaller N the GMRF prior induces a measurable finite-sample
  shrinkage bias in recovered variance (same underlying mechanism as the
  kurtosis bug above: many free grid cells relative to star count). Fixed by
  raising N (a real mitigation), not by loosening tolerances.
- Model correctness fixes (P0): removed the broken `total_flux` term
  (incomplete extended-Poisson likelihood, zero influence on `intrinsic_pdf`);
  replaced the pinned-cumsum random-walk prior with a translation-invariant,
  generatively-sampled intrinsic RW1 prior (increments + mean-centering, not
  a `numpyro.factor` penalty — factors are invisible to `Predictive`, see
  SBC note below); made `smoothness_sigma` grid-resolution-invariant;
  `run(gpu=...)` now defaults to leaving the platform untouched instead of
  crashing on GPU-less machines
- Test coverage for `analysis.py` and the batch/export pipeline (P0):
  `tests/test_analysis.py`, `tests/test_design_matrix.py`,
  `tests/test_pipeline.py`, `tests/test_model.py`
- Fix ruff lint violations (P1): `src/` is ruff-clean; `ruff check src/`
  now runs in CI
- Frequentist coverage tests (P0, `PLAN.md` §1.3): `tests/test_coverage.py`.
  Found the kurtosis tail-leakage bias above — new P0 item added for the fix
- Simulation-based calibration (P0, `PLAN.md` §1.2): `tests/test_calibration.py`.
  Caught and led to fixing a real bug: the RW1 prior's `numpyro.factor`
  implementation was invisible to `Predictive`, so SBC's prior draws didn't
  match what NUTS actually conditioned against. Fixed by rewriting the prior
  generatively (see Model correctness fixes below); now passes cleanly
  (6/6 quantities, p=0.52–0.97, n_sims=30)
- Resolve in-code TODOs (P1): both resolved by the model correctness fixes
  above (density-space TODO resolved as "stay in mass space", documented in
  `plot_result`'s docstring)
- Docs cleanup (P2): removed the orphaned `generate_*_images.py` script pair
  and 15 unreferenced PNGs; referenced the two live-API figure scripts
  (`fig_deconvolution.py`, `fig_summary_metrics.py`) from `examples.md`;
  fixed stale `histLOSVD`/`BayesLOSVD` naming, `docs/conf.py` version
  hardcoding, `.readthedocs.yaml` redundant install step, `.gitignore` beads
  leftovers
- 2D tilt/rho recovery — see `docs/handoff-2d-tilt-recovery.md` for full context:
  - Phase 1: rerun `recovery_curve_2d` at n_real=100, n_stars={435,1600} to get
    a coverage estimate tight enough to call (P1)
  - Phase 2: model correlated measurement errors — `_draw_stars` builds a
    diagonal per-star covariance, but real Gaia has `pmxy_cov` (P1)
  - Phase 3: per-bin trust rule, `RecoveryCurve2D.trustworthy(metric, n_stars)` (P2)
  - Phase 4: 2D skew/kurtosis analogs for HST data (start with standardised
    third/fourth cumulants, not full 2D Gauss-Hermite) (P2)
  - Investigate why sigma_y intervals run ~1.8x the CR bound while sigma_x sits
    at ~1.3x; suspect a `cell_per_sigma` grid-resolution effect on the narrower
    truth axis (P2, bug)
- Fix NNLS with multiple kinematic datasets: figure out correct stacking (P1)
- [DONE] Apply perspective rotation correction to all Gaia PM data (already in `gaia_veldist.ipynb` cells 13-14; noted 2026-12-02)
- SDSS-V data integration and prep pipeline (P1)
- Diagnose and fix cvxopt weight solving broken with h3/h4 (P1, bug)
- Fix Voronoi binning artefacts in low-density outer regions (P1, bug) ×2
- Build PM data prep pipeline (cleaning, membership, coordinate alignment) (P1)
- Run JAM models with PM data only (P2)
- Round-trip integration test: veldist → Dynamite → results (P2)
- Run JAM models with full combined dataset (LOS + PM) (P2)
- Benchmark legacy NNLS vs scipy for speed and memory (P2)
- ω Cen: include outer archival data (Holger's dataset) (P2)
- Orbit integration parallelisation in Dynamite (P3)
- JAM: experiment with dark components as point masses (BH analogues) (P3)
- JAM: test radial M/L ratio variation (P3)
- Bayesian optimisation for Dynamite parameter space exploration (P3, feature)
- Science: DM halo shapes in dwarf galaxies (core/cusp, triaxiality) (P4)
- Science: simultaneous sBH + IMBH modelling, revisit literature detections (P4)
- [IN FLIGHT 2026-09-14] Three Sonnet subagents, one per track, isolated worktrees, no commits. T1 resolution diagnostics (eb550a1a). T2 null-space spatial coupling 1D opt-in (a60dfe89). T3 joint-info gate, analytic only (3fb48ab4). Earlier triple-dispatch failed on API rate limit; worktrees cleaned. Notes update as each lands: findings → docs/inverse-problem-improvements.md + this list. CHECK mid-run: T1/T2 alive but slow (10/18 tool uses), T3 DIED on provider timeout after wandering outside repo (19 uses) — T1/T2 steered to time-boxed interim deliverables, T3 relaunched narrow (analytic-only, in-repo). TAKEOVER 2026-09-14: user directed main-session execution. All three subagents STOPPED with nothing usable (T1 still reading code, T2/T3 empty; ~890k tokens burned). Tracks proceed below in main session, cheapest first (T3 gate → T1 audit → T2 coupling).
- Inverse-problem / tomography methods — see
  `docs/inverse-problem-improvements.md` for the plan (three tracks) and
  `context/tomography_inverse_problems.md` for citations:
  - TRACK 1 (method as-is). Uniform-resolution audit: compute a local impulse
    response / averaging kernel per Voronoi bin from existing posterior draws and
    check whether effective velocity resolution is flat across the star-count
    range. Fessler & Rogers 1996 proves resolution is non-uniform under a shared
    penalty weight; the SIGN must be computed here, not imported (Stayman &
    Fessler measured high-count regions blurring MORE, but for an
    emission-tomography system matrix, and F = M'WM differs). If confirmed, any
    radial trend is partly a resolution gradient - affects shipped results. Fix
    is certainty-weighted penalty scaling (P1, bug-risk)
  - TRACK 1. Report d_s = trace(A) per bin. Run it FIRST against the open 2D
    question of why sigma_y intervals run ~1.8x the CR bound while sigma_x sits
    at ~1.3x - the averaging kernel rows give per-axis smearing directly, so that
    is a real test case rather than a synthetic one. Caveats: softmax
    linearisation; Lambda_prior is singular (3 dims in 1D, 6 in 2D) so needs a
    pseudo-inverse; theory is derived at fixed penalty weight so it is a
    sigma3-fixed slice. Complements, not replaces, RecoveryCurve.efficiency (P2)
  - TRACK 1. Unit test: posterior-MEAN marginals sum to 1 to Monte Carlo error
    (linearity of expectation). Medians do not, which is where 0.85-0.95 comes
    from - a derived consequence, not a tolerance. Fix the CLAUDE.md wording,
    which reads as though it applies to marginals generally (P2)
  - TRACK 1. Check the prior correlation length is short relative to any peak
    separation we claim. Bayes-LOSVD's bimodality failure was an order-2 prior at
    60 km/s sampling; order-1 at 30 km/s recovered both peaks. Same
    grid-vs-regularisation coupling as cell_per_sigma (P2)
  - TRACK 1. Delta-function / checkerboard injection tests as slow tests: the
    recovered posterior mean from a spike truth IS a row of the empirical
    resolution matrix. Reuses the SBC harness, needs new truth generators (P2)
  - TRACK 1. Huber/GGMRF on the RW3 increments of the penalised deviation -
    WEAKENED. gaussian_core already relaxes to a Gaussian, so Merritt's argument
    is answered; what remains is whether p<2 passes one large departure more
    cheaply. rw_order 3-5 measured only 0.13-0.16 h3 retention, so confirm the
    penalty-SHAPE knob differs from the ORDER knob before investing (P3)
  - TRACK 2 (spatial regularisation). Motivation is OCCUPANCY, not accuracy: the
    companion paper's gain was 0.1-0.3%, but shape-information-limits.md says
    MUSE's binding constraint is occupancy not errors (152 stars/bin vs 398
    needed) and bigger bins were declined - so spatial coupling is the only way
    left to buy effective occupancy (P2)
  - TRACK 2. Couple the NULL-SPACE coefficients only (v0/s0 in 1D, the 6
    bivariate-Gaussian components in 2D), not every velocity channel: ~2-6
    coupled numbers per bin instead of K, the velocity-dependent-sigma_CAR
    problem does not arise, much lower funnel risk, and it borrows strength on
    exactly the quantities the acceptance criterion names. build_gmrf_precision
    is already an ICAR - point it at a Voronoi adjacency graph; dense is fine
    there (n_bins x n_bins). Validate in 1D against the existing SBC and
    coverage gates: better point estimates with worse coverage is a failure (P2)
    [NEGATIVE 2026-09-14] Confirmation round (B=30 x 2 seeds, pooled n=60):
    v0-coupled proper CAR (alpha=0.9, non-centred) gives v_mean RMSE 4.26 vs
    4.22 independent (zero gain) and coverage 0.38 vs 0.60 (active degradation,
    ~3sigma). Prototype's -26% at B=15 was seed luck. sig_sp unstable across
    seeds (2.97 vs 1.25) - funnel signature. NO-GO at this design; do not build
    src/veldist/spatial.py. Revisit only with a different design (e.g. fixed
    spatial scale, or coupling s0 instead of v0).
  - TRACK 3 (joint LOS+PM 3D). GATE FIRST: extend the Gauss-Hermite attenuation
    result to cross terms. <v_los v_x> is constrained only by the N_both overlap
    stars, attenuation (1+r^2)^-1 per component. If N_both is small the
    anisotropy is unconstrained regardless of architecture. RESOLVED 2026-09-14 (main session): formula verified <3% by simulation; N_both counted = 101/bin median (min 57), 100% of fiducial MUSE stars have HST PMs. Per-bin 3σ threshold ρ≈0.30; physical signals ρ~0.05-0.15 need spatial pooling. Verdict: CONDITIONAL GO — joint 3D only with ellipsoid pooling (Track 2 generalised); standalone per-bin 3D NO-GO; outer field NO-GO. See docs/inverse-problem-improvements.md §3.6. (P1)
  - TRACK 3. Build inside gaussian_core, not by bolting v_los onto the 2D
    solver: the 3D null space {1,x,y,z,x^2,y^2,z^2,xy,xz,yz} is exactly the
    trivariate Gaussian log-densities, i.e. the full velocity ellipsoid left
    unpenalised, so the smoothness prior cannot shrink anisotropy toward
    isotropy. Partial observation falls out of the design matrix: a missing axis
    contributes a row of ones (marginalisation), so RV-only stars are
    ones(Kx) x ones(Ky) x m_los, and PM-only stars are M_pm x ones(Kv). Same
    mechanism as Extreme Deconvolution's missing dimensions. Gated on the item
    above (P2)
  - TRACK 3. Use FACE-ONLY (6-)connectivity in the joint cube. Two axes are
    proper motions and the third a LOS velocity, so a corner-touching neighbour
    spans a diagonal in a space with no common metric across axes and
    diag_weight=1/sqrt(2) is meaningless (build_gmrf_precision's docstring
    already flags this for non-square cells). Verified: the DCT basis
    diagonalises Q exactly for edge-only connectivity and NOT for the default
    8-conn (max offdiag 1.04 at k=9), so face-only also makes the analytic
    lattice-eigenvalue route exact, removing the O(k^6)->O(k^9) pinv blocker.
    Also needed: Kronecker-sum structure instead of the dense (n_cells, n_cells)
    precision, and the matrix-free cumsum route from 1D instead of a Cholesky
    factor. NOTE: there is NO "-12% drift bug" in _gmrf_deviation_scale_2d - the
    constant is supposed to vary with k, that is what the Sorbye-Rue
    standardisation does (P2)
- [x] 2026-11-24: gprun2 stopped in iteration 7 (watcher died with ssh; killed 09:37 local); 9 unfinished
  iteration-7 rows dropped (backup all_models_with_iter7.ecsv.bak, libraries in gprun/aborted_iter7/); 78 done.
  NEW BEST: orblib_006_002/ml02.95 (ml 2.952, M_IMBH 2.46e4) kinchi2 14042.6 (-646 vs 001_001); update paper text,
  r6, r9 when stage 3 lands.
- [x] 2026-11-24 09:48 local: stage 3 `gpfill` launched (config_stage3.yaml: ncpus 13, total_cores 52; 13 rows,
  orblib_007_000..012, 012 = gold standard). Stretch s1 identity solve running (`stretch_s1`); cross-checks
  ml3.065/ml3.165 wait for s1 (user).
- [x] 2026-11-24 stretch results. s1 identity: per-set sum 14688.97 vs 14688.96 (pass). Cross-checks vs s1:
  ml3.065 +2333 (integrated orblib_000_000: +2167), ml3.165 +5984 (orblib_001_000: +5202). NOT decisive: the
  references hold m-bh/mscale fixed while the stretch scales all masses by k (+3.4%, +6.8%), so the gold model
  (orblib_007_012, every mass x k) is the real test. Laplace sums reproduce the solves exactly.
- [x] Exact-check discrepancy explained: stat_exact floors p at 1e-300 (+1381.6 per p<=0 star), and the p<=0 count
  changes between solves (HST 121 -> 84 -> 58). Without the floor, exact vs Laplace (HST): +2030 vs +2000
  (ml3.065), +4675 vs +5011 (ml3.165). Gaia about 2x apart (142 vs 311, 439 vs 906); small. ml_stretch_compare.py
  now reports the floor-free exact column and the p<=0 count change.
- [x] 2026-11-25 01:36 local: ml2.76 stretch done (s 0.9648). Laplace vs s1: hst -834, gaia +160, veldist -116,
  lvm +122, total -668 (lower Υ preferred on this library); p<=0 HST stars +183. Compare with the gold model
  (orblib_007_012) when stage 3 lands.
- [ ] CORRECTION to the exact-check entry above: the count-based floor removal is not a clean test (stars that
  enter/leave p<=0 keep their finite value on the other side). Matched apertures (no p<=0 star in either solve;
  80-99% of stars kept), exact + jac vs Laplace + jac + E0: ml3.065 +664 vs +2238, ml3.165 +2616 vs +5714,
  ml2.76 +2577 vs -755 (opposite sign). The exact statistic at the Laplace-optimal weights is not what the solve
  optimises, and the dropped apertures hold the fast stars that carry the Υ signal, so the exact cross-check is
  inconclusive; the integrated references and the gold model are the tests. (Earlier +2030 vs +2000 agreement was
  coincidental.)
- [x] 2026-11-25 ml2.86 stretch (s 0.9821): Laplace vs s1 hst -1019, gaia -50, veldist -61, lvm +57, total -1073.
  ml2.66 not run (moot after the gold test below).
- [x] 2026-11-25 GOLD TEST FAILS. orblib_007_012 (every mass x 0.93086, Υ 2.760) solved privately
  (stretch/gold, gold_setup.sh; kinchi2 14736.30 = gpfill's own solve). Gold - s1: hst -335, gaia +117, veldist -117,
  lvm +383, total +47. Stretch ml2.76 - s1: hst -834, gaia +160, veldist -116, lvm +122, total -668. Off by 715
  (hst 499, lvm 261; veldist agrees) vs ~100 expected. The stretch overstates the gain at low Υ, so the data-stretch
  mode is NOT implemented and reuse_orblib_across_ml stays False. Lead: the library's velocity histograms have a
  fixed km/s range, so stretching the data (1/s = 1.036) pushes fast HST stars past the edge (+183 p<=0 stars at
  ml2.76) while the gold library keeps them inside; LVM may be library noise at large radius. Not pursued unless the
  stretch is needed again.
- [x] 2026-12-05/06 gold-test decomposition (docs/ml-reuse-investigation.md follow-ups 1-2):
  - LVM bug fixed and confirmed: ml2.76_lvm minus gold LVM is +0.8.
  - Gold solve converged: stretch weights beat it on kinematics only by breaking the mass constraints 150x.
  - Fixed-weight HST -201 is a cell-width effect.
  - Gold vs s1 orbits differ by saturated chaos. Integration is bit-reproducible, and a 1e-9 nudge or a 1e-6 scaled copy gives the same per-orbit L1 as the Υ rescaling (tubes 5.7%, boxes 26%).
  - Seed replicas barely move trajectories (L1 ~1%), so seed-based library-noise numbers (including the IMBH item below) are lower bounds.
  - dr4mge_ml (rejected model-hist reuse) killed 2026-12-05 23:02 UTC.
- [ ] Realisation-noise replicas running (node-11 tmux replicas, jobs/replicas.sh, logs/replicas.log, $W/noise/s1rep and goldrep). Each is s1 or gold with masses x(1+1e-6), giving one realisation draw each. Started 2026-12-05 23:47 UTC, ~6-8 h. Then:
  - (a) set the gold gap (~455 after the LVM fix; HST ~290 after the cell-width term) against replica scatter;
  - (b) Υ bias of the cell-width term (~5.7e3 per unit s) vs the χ² curvature in s;
  - (c) if both pass, implement the data stretch (LVM hist pinned).
- [x] 2026-11-25 Stage 3 done (gpfill exit 0; the tracebacks are multiprocessing tmp cleanup, harmless). NEW BEST
  orblib_007_005 (M_IMBH 1.0e4, ml 2.926, q 0.637, mscale 0.929) kinchi2 13696.9, -346 vs 006_002 (14042.6, M
  2.46e4). Its family: M 1.0e4 13696.9, 1.25e4 13765.7, 1.5e4 13930.6, 3.2e4 13975.8. The minimum is at the lowest
  M sampled, so the IMBH mass is unconstrained below 1e4 in this family: needs a lower-M profile (and a library-noise
  check) before any paper update.
- [x] 2026-11-26 consolidation: docs/imbh-status-2026-11-26.md. GP refit on 91 models: LOO rms 421, profile min
  8.5k but every Delta within 6k-32k is below the surrogate error; enclosed_mass.py done ($W/gprun/enclosed_mass.npz;
  no IMBH<->sBH trade). Escape (escape_check.py, z = 0): 2D speeds bind for M >= 1.25e4; preliminary 3D speeds
  favour M ~3e4. The 1e4 minimum is inside the noise band, not in tension with the fast stars.
  GOLD VERDICT IS CONDITIONAL: 715 is a failure only if the library noise is <~100 (not measured).
- [ ] Library noise (decides kappa, profile significance, gold verdict): replicas of 007_005 and 007_008. A new
  random_seed does change the integrated orbits (12/12 records differ), so seed replicas count as noise.
  [2026-11-26] Running ($W/noise/, noise_setup.sh + noise_build.py + regrid_one.py), 3 per model: seed4243,
  seed4244, logrp (logrmin -0.4517 / logrmax 3.7483, +1/3 energy step). Results ~2026-11-27 midday; dithering 3->4
  not launched. Compare with originals 13696.9 / 13975.8 and Delta(3.2e4 - 1e4) = 279.
- [ ] 2026-12-01 HST STATISTIC: SIMPLE EXACT LIKELIHOOD (user: HST must be explainable, full distribution, no
  moments). Offline on the seed4243 splits (work/dir_deriv.py, grad_mismatch.py): the pass-1 -> pass-2 step is UPHILL
  for HST at t=0 (d/dt exact +402 at 1e4, +327 at 3.2e4; Gaia -100/-120, MUSE -33/-41); pass 2 also worsened the
  solver's own quadratic terms (mass rows +282, LVM +16). Re-expansion floor explains only -42/-54. Suspects:
  ridge_lambda 0.03 (P += 0.03 mean diag P, i.e. shift * sum col_i^2 w_i^2 with col from each pass's Laplace curvature
  ~1/p0^2: penalises orbits feeding low-p stars) and the sharpened star rows: production HST pack has 6.95M of 13.6M
  kernel entries NEGATIVE (Gaia 1.4M of 9.6M), so p<0 for h>=0 and the "exact" objective is neither a likelihood nor
  convex. prod/input/.../hst_veldist_pm_2dhist_unsharpened.npz = same stars/apertures/h0, all entries >= 0.
  T2 RUNNING (launched 08:53, tmux t2_005/t2_008, work/t2_*.sh): unsharpened HST + ridge 0 + 3 passes, every pass
  split (split/*_us0_p{1,2,3}.npz); score with work/t1_score.py split us0. T1 (sharpened, ridge 0) was stopped to make
  room. Pass: exact objective falls every pass -> path A = exact per-star likelihood with nonnegative kernels, Newton
  about the current model, no ridge (or a fixed, stated one), floor = physical field fraction. Open: Sheppard
  sigma bias of unsharpened rows (~0.1-0.24 km/s at 7.2 km/s cells) and whether it is mass-dependent.
  DIRECT EXACT SOLVER (experiments/fitstat/direct_exact.py, node $W/proto/): one 17-min library read -> sparse H
  (HST nnz 8.9e8; cache 14 GB), objective+gradient 2-5 s, L-BFGS-B with sum(w)=M via a multiplier. Gate passed: at the
  pass-1 weights it reproduces hst_split per set to 0.1 (both masses); gradient vs finite differences 1e-7 / 1e-10.
  Gaia/MUSE unsharpened by rows @ S^-1 (unsharpen_star_rows.py; on HST reproduces the true unsharpened rows to 1.3e-6);
  inputs $W/prod/input/NGC5139_perstar_xeast_us/, configs noise/*/config_dx.yaml. After 3000 iterations (~50 min,
  not certified converged, tail ~1/50 evals; sum(w) 5-7e-4 low, multiplier loop still running):
  total gain 7604 (1e4) / 10187 (3.2e4), mostly intrinsic mass rows (-6477 / -9067); kinematics -1139 / -1135.
  Delta(3.2e4-1e4), f=1e-3: HST -12.7 (R<30": -199), Gaia +111, MUSE +16, LVM -51; kinematic sum +63.
  Unsharpened at the old pass-1 weights: HST +47 (R<30" -199). Sharpened old: HST -554 (R<30" -258).
  So most of the old HST -554 was the sharpened rows; the R<30" Delta ~ -200 is stable across weights and rows.
  Intrinsic mass rows differ by +13.6k between the masses (not kinematic; check what drives it).
  Equality now exact by w = T u / sum(u) (multiplier loop dropped: it let sum(w) run off from a far start), L-BFGS-B
  restarts on false "relative reduction" stops. Convergence: 1e4 continued 18458004.2 vs cross-start (from the 3.2e4
  weights, start F 3.0e7) 18458007.9 -> agree to 3.7. 3.2e4 continued 18471695.7; its cross-start stopped falsely at
  +494 and is re-running with restarts (x008b). Converged pair (dxc), Delta(3.2e4-1e4): HST -9 (R<30" -199),
  Gaia +111, MUSE +16 (whole set: no positions), LVM -51; R<30" HST -206/-199/-175 at f 1e-4/1e-3/1e-2.
  2026-12-01 evening: x008b agreed (1.9). Newton-CG (exact Hessian-vector products, Newton-decrement stop) added,
  toy-tested (3 its, 1e-9 of SLSQP) and Hessian fd-checked (1e-15); node benchmark n005 running (n008 stopped: keep
  node use low). Variance equalisation along an M/L ray (extra (smax^2/s^2-1) h^2/12 per star) FAILS in
  ml_stretch_alias.py: trend 361 per 0.01 (stretch 315, stretch_sh 21), argmin s 0.960 vs exact 0.9775. The
  unsharpened bias is not an s-artefact but the flat-in-cell Sheppard bias of the fit itself (fresh unsharpened library
  too: argmin 0.965): sigma^2 + h^2/12 -> s low by ~h^2/(24 sigma^2) ~ 1.5%, Upsilon ~3%. No linear non-negative row
  or model fix can remove it (any positive reconstruction adds >= h^2/12). Options: finer HST/Gaia PM cells in the
  library; or accept for Delta(M_BH) at matched nuisance and correct/flag absolute Upsilon.
  Projected Newton-CG STALLS (toy: steps -> 0 at est gap ~3e3; node n005: step 3e-11 at +57): the Euclidean simplex
  projection + active set. Replaced by barrier_newton (log-barrier interior point, projected PCG, fraction-to-boundary,
  +inf outside dom F; certificate F - F* <= n mu): toy fits certified to 0.003, match/beat 20000 EM iterations by
  0.03-1.2, 50-70 Newton its but CG grows to 100-300 per step near the end (~5000 Hv: ~3 h on the real problem at
  2 s/Hv) -> needs warm start at small mu + working set + better preconditioner before it is the production default.
  Fitted-weight toy (sharp_domain_toy.py): Delta(B-A) exact/flat/sharp +4.0/-0.8/-0.7 (20k), +0.7/-0.1/-0.4 (50k):
  flexible weights absorb the cell bias; the fixed-model mock (bias up to 700) and this bracket reality; decide on real
  data (one direct solve per mass with sharpened rows on their domain vs the unsharpened dxc solves).
  NEXT: x008b agreement; replica pairs (seed4244, logrp) and matched M/L (m10_ml288, m32_ml288) on the direct solver
  (17 min capture + ~1 h solve each); outer HST +190 is not null -> nuisance mismatch test via matched M/L.
- [ ] 2026-11-27 LIBRARY NOISE + STATISTIC SYSTEMATIC (kinematic M_IMBH profile). Noise replicas
  ($W/noise/*/result.npz): 007_005 (1e4) 13696.9 / 13684.6 / 13690.8 / 13670.1 (logrp), sd ~11; 007_008 (3.2e4)
  13975.8 / 13939.6 / 14003.7, sd ~32 (HST); replica-total scatter of the gap ~30 (per-aperture noise is coherent,
  so the pair-difference estimate 8 is too low). logrp of 007_008 pending.
  hst_split.py + split_compare.py on the seed pairs ($W/split/): HST Laplace Delta(3.2e4-1e4) +233/+289 but
  floor-free EXACT per-star -605 (matched stars; Z_star -8.8, aperture-block -5.8, kappa_eff 2.3). Laplace by radius:
  R<50" -302 (exact -492), R>50" +535 (exact -113); Gaia +62 (exact +19), MUSE +22 (exact +5), LVM -62. So the
  Laplace preference for 1e4 comes entirely from data where the IMBH does not act, and the reported statistic
  (Laplace about the DATA h0 at the re-expanded weights) is not the exact likelihood at those weights. No grid-edge
  loss (captured ~1.000), p<=0 167 vs 165. gp_argmin.py: the GP's +40 at 31.9k is extrapolation (sd 639).
  OPEN before any conclusion: (1) convergence, reexpand 2 on the seed4243 pair (split_b job); (2) floor sensitivity
  of the exact Delta (f 1e-4/1e-3/1e-2, ~24 stars p<=0 in one model only); then re-score gold vs stretch ml2.76 and
  the three 3.2e4 re-tunes (retune_setup.py: ml 2.88, mscale 0.80, rscale 0.70; $W/noise/m32_*) on the exact
  statistic. Stage-3 ranking, GP profile and the gold verdict all rest on the Laplace-about-data statistic.
  [2026-11-27 eve] logrp pair (radial grid shifted): 007_008 logrp 14206.0, so Laplace Delta +536 (HST +465, Gaia
  +98, MUSE +22, LVM -49); 007_008 replica sd now ~120. Exact matched-star: HST -312 (Z_star -4.2, Z_block -2.9),
  Gaia +51 (Z_block +3.3), MUSE +7, so exact total ~ -300 (seeds ~ -640). Laplace-minus-exact HST is stable (838
  seed / 777 logrp): the statistic bias is ~800 against 3.2e4 regardless of library; library noise shifts both by
  ~300 coherently (per-aperture corr 0.94), far above the independent-aperture estimate (~22). Exact sign holds,
  significance ~3 sigma once block correlation and library noise are counted.
  [2026-11-27 late] CONVERGENCE FAILS. reexpand 2 on the seed4243 pair: reported Laplace HST worsens by +1408 (1e4)
  / +1630 (3.2e4); p<=0 HST stars 167/165 -> 417/334; floored exact HST (true m_s, work/floor_exact.py) worsens by
  ~+5400 / +4800 at f 1e-3. Exact Delta(3.2e4-1e4) at f 1e-3: HST -554 (pass 1) -> -1164 (pass 2), Gaia +20 -> -51,
  total ~ -590 -> ~ -1295. Pass 1, f 1e-3, all three libraries: HST -554 / -561 / -292 (logrp); floor-sensitive
  (f 1e-2: -337 / -320 / -96). The re-expansion (Laplace about the model, floor 1e-3) moves AWAY from the exact
  optimum, emptying cells under observed stars; neither pass is an exact profile likelihood, so no exact-statistic
  Delta is final. Needs weights optimised on the exact (floored) likelihood itself (e.g. EM / mix-SQP polish from
  the pass-1 weights) before any M_IMBH conclusion.
  [2026-11-28] PAUSED for a couple of days (user). Independent review: docs/imbh-statistic-review-2026-11-28.md
  (undamped Newton re-expansion; damped line search on the floored exact objective recommended; cut the GP profile).
  Resume with its offline t-scan between pass-1 and pass-2 weights. Re-tunes m32_ml288b / msc080 / rsc070 were
  still integrating on the node (results to $W/noise/m32_*/result.npz).
  [2026-11-29] Re-tunes done (Laplace, pass 1, one library): 3.2e4 ml 2.88 13490.4 (HST 9818.5), mscale 0.80
  13747.6, rscale 0.70 13997.6; vs 1e4 libraries 13670-13697. Launched retune_m10_ml288 (1e4, ml 2.88,
  orblib_100_003) for a fair M/L comparison. Offline t-scan (work/t_scan.py, f 1e-3, MUSE+HST+Gaia, no LVM/mass
  rows) between pass-1 and pass-2 weights, seed4243: monotone increase from t = 0 for both models (HST +9 at
  t 0.02, +160 at 0.2), t* = 0, so pass 1 is best along the re-expansion direction and damping that direction gains
  nothing. Pass-2 HST damage: newly zeroed stars +2457 / +1624, the other stars +3018 / +3200 (the +3-per-star
  account explains about half). Delta(3.2e4-1e4) exact floored, pass 1: -527 (HST+Gaia+MUSE).
  [2026-12-01] retune_m10_ml288 done: 13645.0 (HST 9917.7, Gaia 1395.6, MUSE 487.0, LVM 1844.7); at matched ml 2.88,
  3.2e4 beats 1e4 by 155 on the Laplace statistic. Handoff: docs/handoff-imbh-2026-12-01.md.
- [ ] Fast-star raw tables along the profile (M 1e4, 1.5e4, 2.5e4, 3.2e4 at the 007 nuisance values); term (a) on the
  raw v2D marginal; term (b) needs Goold's final RVs (102-star table + final A-L).
  [2026-11-26] Running fs_007_005..008 ($W/faststar/table_007_00X.npz). 007_005 (M 1e4) done: term (a) 207.0
  centred / 204.5 marginalised, sum P(sel) 0.55 (006_002: 182.9 / 185.5, 2.48; ~5.5 observed). Main penalty: the
  0.87" fast star is background-like at 1e4 (member/bg density ~1e-7). Clean mass comparison = 007_008 (same nuisance).

### Future options (not scheduled; user 2026-11-24: "future options we could test")

- Orbit-weight marginalisation instead of profiling (calibration kappa):
  - (a) exact truncated-Gaussian HMC (Pakman & Paninski 2014) on the Laplace posterior, whitened with the factored P + rho I; one model first (006_002). Output: weight posterior, induced Delta chi2 spread, fast-star term (a) propagated. Compare with the frozen-curvature bootstrap.
  - (b) Behroozi ray-tracing sampler (arXiv:2510.25824) with stochastic (aperture-subsampled) gradients on the EXACT per-star likelihood; its edge over HMC is noise-tolerant gradients and hard walls (w >= 0).
  - Caveat: marginalising turns the profile into an evidence that depends on the weight prior in unconstrained directions; needs a principled prior (e.g. smoothness over the (E, I2, I3) grid).
- binference (github.com/joshspeagle/binference): same model as our exact statistic (L_ik = (M_i A)_k, orbit weights = simplex fractions). Ideas, not a dependency: selection-on-truth normalisation (cross-check of fast-star term a), Dirichlet-tree / logistic-GP priors as principled regularisation, mix-SQP for exact-statistic MAP (stretch goal D). Too small-scale to use directly (dense L, NUTS metric <= 500 dims).

- [x] 2026-12-02 Gaia DR4 RVS veldist pack (omegaCen/gaia_dr4/analysis/rvs_veldist_input.py, make_rvs_veldist_nb.py): 2,440 stars (G_RVS<=14, non-variable, alias-clipped, APOGEE frame, f(G_RVS)-scaled errors), 24 PowerBin bins (~100 stars), all solved; moment/veldist sigma 1.02 (16-84% 0.97-1.08); sigma 5.7-16.4, v +-6. Pack: dynamite_dataprep/NGC5139_input/gaia_dr4_rvs_veldist (x-West) and _xeast (convert_datapack aborts on missing LVM/HST files after the LOS set; LOS set converted, GH via _convert_gh). Dipole 322 deg vs PA_KIN 345.7 (23 deg off; tol 8 tripped; RVS fit_kinematic_pa is +-90 deg 3-sigma, so treated as noise).
- [x] 2026-12-02 DR4 blending flags (analysis/blend_flags.py -> data/blend_flags_members.parquet; blend_tests.py). XP: HK residual scales with BP contaminated+blended transit fraction (5-10': 0 -> -0.06, >0.4 -> -0.94); use fcb==0 and R>10' for populations. RVS: APOGEE z unaffected by deblended fraction / chisq_p; per-star-error MLE sigma split by G_RVS shows hi vs lo deblended agree within ~1-2 sigma except faint 8-12' (11.7 vs 8.6); the earlier crude robust-sigma gap was mostly a magnitude mix. No cut applied.
- [x] 2026-12-02 X10 rebuilt (xp_figs.py B): CaHK inner drop is crowding+blending. fcb==0 cuts it 5-7' -0.18 -> -0.06, 7-10' +0.015 -> +0.036 (outer +0.06-0.07). Bright-neighbour count (members within 3", <3 mag fainter) gives a monotonic drop even at 8-15' (0 nb +0.05, >=4 nb -0.17).
 mixture model on (dHK, dCm); 1P/2P kinematics.
- [ ] convert_datapack: make it skip datasets absent from src_dir (fails on partial packs).
- [x] 2026-12-02 External review fixes. omegaCen/gaia_dr4: X11 metal-rich/poor labels were inverted (dhk>0 = stronger CaHK), fixed + rerun (metal-rich third now coldest inside 15'; inner thirds still crowding-contaminated); kinematics_cut: MF/ETA now set before sig_ref, kin_cut.md suffixed for non-default ETA, rerun at 0.06; D=5.494 in membership_v2/poc/diag, firstlook, vr_check (membership NOT rerun: effect ~0.002 mas parallax, ~0.001 mas/yr perspective); xp_popsep P3 ridge fitted at R>10' and unused weights removed (OLS deliberate); dr3_vs_dr4 nested-release z uses sqrt(s3^2-s4^2) (z_ra 1.24, z_dec 1.30); dr3_vs_dr4_veldist vT_err from (v1,v2) directly. RVS zp per bin 0.12/-0.22/-0.36/0.12/+0.89(n=60, ~1.2 sigma; outside keep) -> no change; MUSE -5.9 km/s on 7 crowded 4-5' pairs open.
- [x] 2026-12-02 direct_exact.py: feasibility th capped at 0.5; centring convergence recorded, log says NOT CERTIFIED when unconverged; warm start (--start-gap) lifts near-zero weights to w=mu/r before Newton (toy: certified, F matches cold solve). Watcher is NOT running (log ends 08:49); the next scp picks up the fix.
- [x] 2026-12-02 Intrinsic mass rows (node job quadres2, work/quadres/): chi2 36712 (1e4) vs 50324 (3.2e4) = +13.6k; b identical (=100 every row, i.e. 1% per cell for all 16000 cells), row norms span 1e4-1e13. 70% of chi2 in top 1000 rows. With (r,th,ph) C order: delta concentrated in axis-1 index 0-3 (11k of 13.6k) and outer shells 13-40. It is the library's ability to hit every 3D cell to 1%, not data.
- [ ] Test: re-solve both models with intrinsic rows at 10% (or dropped, sum constraint kept) and check whether outer-HST +190 / Gaia +111 vanish. Confirm grid index order (r,th,ph) from DYNAMITE.
- [x] 2026-12-02 DR4 PM pack -> x-East (NGC5139_input/gaia_dr4_veldist_xeast); dynamite_frame.convert_datapack(partial=True) for single-dataset packs, gaia_dr4 added to the optional PM list. RVS pack reconverted the same way.
- [x] 2026-12-02 1P/2P from XP (omegaCen/gaia_dr4/analysis/xp_pops.py -> results/xp_pops/): R>8', 11.5<G<15.5, fcb==0, <=1 bright neighbour within 3", dHK>=-0.3 -> 1,424 stars. Supervised XD on 560 APOGEE anchors ([Al/Fe] 0.5 split): held-out accuracy 0.86 (purity 0.83, completeness 0.78; 0.94 for p<0.2/>0.8). 2P fraction 0.42. (Unsupervised XD failed: split the metallicity tail, accuracy 0.32.)
- [x] Kinematics R>10' (kinematics_cut good sample): 2P sigma_T lower, sigma_R equal. XP p-weighted, vT(R) detrended: dsT -0.96+/-0.37 (bootstrap -0.99+/-0.31, 1% >= 0), dsR -0.30; APOGEE labels alone: dsT -2.02+/-0.58. Same sign in all three dHK and [Fe/H] terciles (stronger metal-rich). Anisotropy ratio difference itself only 1.4-1.6 sigma. Gemini review in results/xp_pops/gemini_review.txt.
- [ ] Open from the review: joint kinematic mixture instead of p-weighted likelihood; full-pipeline bootstrap incl. anchor fit; Cm-HK error covariance (S diagonal now); elliptical radii / v_T(R,phi) model; check literature (Bellini+18, Cordoni+20) for the same sense.
- [x] 2026-12-02 xp_pops pushed: exact Cm-HK error covariance (xp_popsep cov_Cm_HK, corr ~-0.08); held-out p calibration good (0.06/0.05, 0.30/0.23, 0.50/0.43, 0.70/0.79, 0.96/0.94); JOINT kinematic mixture (p N2 + (1-p) N1) R>10' detrended: dsT -1.86+/-0.48, dsR -0.52+/-0.50, sT/sR 0.96 vs 0.81; full-pipeline bootstrap (anchors+stars, 40): dsT -1.88+/-0.49, d(sT/sR) -0.144+/-0.065, 0/40 >= 0. Extended R>5', G<16.5 (2,854 kin stars): dsT -1.75+/-0.38, d(sT/sR) -0.168+/-0.057. RVS LOS joint mixture with rotation (PA 104.3): sigma_LOS 2P-1P -2.24+/-0.63 at R>10' (2P colder in BOTH tangential components -> radial anisotropy in 3D).
- Literature: Bellini+2018 (2018ApJ...853...86B, HST field at 3.5 r_h) already found 2G more radially anisotropic than 1G (1G isotropic) in omega Cen; Cordoni+2020 (2020ApJ...898..147C, Gaia DR2) found both N-rich and N-poor radially anisotropic. Our result = confirmation over 10-30' + LOS, not new on its own.
- [x] 2026-12-02 Direction study: dr4_gc_prep/census/ (census.csv 170 GCs, rotation_sn.csv, direction_memo.md). 12 GCs viable for dispersion differences (9 already published), rotation differences detectable to ~1 km/s (3 sigma) in ~6. omega Cen dvT(2P-1P) +0.3+/-0.6 km/s. Reviews: anisotropy/concentration generic; discriminants = escaper composition, rotation; Gaia RVS not competitive for binaries (omega Cen 1P 0.079 vs 2P 0.089 RV-variable, not a measurement).
- [ ] Implementation agents running (dr4_gc_prep/mp_pipeline/{data,membership,kinematics,populations}, BRIEF.md): check their design.md before any downloads beyond the pilot four.
- [ ] (long-term, after the DYNAMITE project) omega Cen population-resolved orbit models: chemistry-tagged orbit weights in DYNAMITE. Step 1: mock recovery of 1P/2P orbit-distribution differences with real errors and 86% tagging accuracy (see dr4_gc_prep/census/direction_memo.md).
- [ ] 2026-12-02 mp_pipeline scope expanded (BRIEF.md): observables = concentration, 2P fraction to beyond r_J, LB rotation + 3D rotation vector, sigma/anisotropy profiles, extra-tidal drift, continuous chemistry, cross-cluster hierarchical model; clusters Tier A (12) + Tier B (~25). 7 agents: data, membership, populations, kinematics, hierarchy, escapers, validation. Heavy jobs serialised by mp_pipeline/heavy.sh.
- [ ] 2026-12-02 19:33 laptop OOM + reboot. mp_pipeline/heavy.sh now has a watchdog; all 8 agents resumed with the "After the laptop OOM" section of BRIEF.md and the Gemini plan review (mp_pipeline/gemini_plan_review.txt: escaper kill-gate first, N-sensitive anchors, 1-predictor hierarchy, stream coordinates and a flexible outer profile). The user's gp_iso jobs died in the crash; not restarted.
- [ ] Node S3 fetch (astro-node-12, dr4_gc/logs/s3fetch2.log): 47 Tuc done and rsynced, M4 in progress. The aux/flags stage failed on 47 Tuc and M4 (cursor bug, fixed 20:10); rerun 'fetch.py aux' for all clusters after the main run. 429 rate limits slow the cones (M4 332 s).


### DR4 MP status 23:20 CET 2026-12-02
- Node SSH still down (ControlMaster gone); node jobs run unattended. Need `ssh -fN astro-node-12` to sync NGC 6397/M15 XP + rest.
- xpcluster matched-radius: radius explains part of the Milone offset (Cordoni outer 0.2-0.3 below inner) but XP f2P does not track literature (Spearman ~0); 47 Tuc and M5 XP f2P (0.46/0.59) below reweighted APOGEE tag fraction (0.81/0.82) -> internal calibration inconsistency; G-dependence check requested. f2P NOT a literature-comparable quantity yet; kinematics uses class likelihoods only.
- populations: M3 Al threshold check requested.
- populations M3: Al split sits at a real gap, but the APOGEE Al-tag 2P fraction falls with G (0.57 at G12-13 -> 0.16 at G15-16); production anchors mostly faint, 17% 2P -> M3 f2P=0.14 biased low. Same G-dependence suspected in 47 Tuc/M5 (xpcluster check running). f2P = rank/probability only; M3 flagged GO-thin.
- xpcluster G-shift: mixture reproduces tag fractions on anchors (all 7 clusters), but anchors are ~all in the brightest G tercile; bulk score shifts low at faint G -> p_2P uncalibrated in faint half. Kinematics asked for bright-tercile robustness row. Fix (later): faint anchors or G-dependent class density.
- 23:35 kinematics 9 clusters done: only 47 Tuc claimable (sign); amplitude checks running (calibrated null, bright 1P ratio, SMC leakage, Stetson C_UBI external labels). Hierarchy v2: bright-tercile signal = 47 Tuc alone. See direction_memo.
- 23:49 user approved the stage-2 XP read (r_t-r_J, NGC 3201/6752) and "pull all the data you need". The escapers agent is fetching via fastxp. Node sweep complete; rsync of all 41 GC + 5 OC to the laptop is running.
- 23:55 user: apply the 47 Tuc amplitude checks to every cluster. Phase 1 (kinematics): the 8 calibrated clusters. Phase 2: membership -> populations for all remaining 31 GCs, then kinematics. 47 Tuc closed: d between -0.27 (C_UBI, APOGEE-calibrated) and -0.44 (XP).
- 00:25 Escaper stage-2: NO-GO for NGC 3201 (29 usable stars, f2P zone 0.52+-0.15 vs inner 0.66) and NGC 6752 (9 stars). The calibrated classifier only reaches G<16.5. Kill-gate closed: NO-GO everywhere at present calibration.
- Performance review (mine + agy, mp_pipeline/review_performance.txt): closed-form 3x3 lnN is 7x faster (exact); per-fit re-JIT in kinematics Fit/cellfit and per-annulus re-JIT in membership dominate; production.py Brent loop. Agents implementing with regression checks.
- Heavy jobs moved to astro-node-12: node/submit.sh queues jobs, the worker runs 16 in parallel (tmux dr4_gc:mpq), node/pull.sh fetches results, and paths are rewritten on the node. jax and sklearn installed in the node venv.
- PM covariance audit (user): per-star pmra_pmdec_corr is used and rotated correctly; kinematics uses a flat s_err=1.1 while membership fits sA 4-7 for bright stars at 2-5 rh. Kinematics asked for a free error scale per G tercile, a fixed-s scan, the VB21 small-scale correlated term, and a CF-source check.
- 07:00 CET 2026-12-03: laptop slept and lost internet. Node SSH is down; membership, validation and populations_mp agents died (ENOTFOUND), resume after reconnect. Kinematics finished: speed-up 4-5x plus a Newton polish (old L-BFGS fits stopped at |grad|~0.1, values shift <=3.4e-4). PM-cov audit: 47 Tuc d_ratio is insensitive to the error scale (-0.439 at s=1-1.5, -0.457 at s=7), to the RT covariance and to the VB21 small-scale term (0.001). 11 kinematics jobs queued on the node, not yet confirmed running.
- 09:30 populations rebuilt with the validation DR4 anchors (anchors at any radius if uncrowded or R>=4'; AUC<0.7 means NO-GO). GO: 47 Tuc, M5, NGC 6752, NGC 3201, M13, NGC 6397, NGC 2808, M3, M10. GO-caveat: omega Cen, M22. GO-thin: M4, NGC 1851, NGC 6352, NGC 362, M12. NO-GO despite anchors: NGC 288, M107, M79 (no XP signal). The kinematics node jobs must be rebuilt from these products and M10 added once node SSH is back.

- 2026-12-03 10:18 CET (DR4 MP):
  - Crowding: the official DR4 C* colour term f is recovered exactly from the archive function. Reference doc: mp_pipeline/xpcluster/dr4_blending_reference.md.
  - All-sky v2 fetch (as2_b0-9) is running on node-11. It includes DPAC transit-crowding counts, harmonic amplitudes, SEAPipe neighbours and the official-f switch.
  - M54, M2, M28 and NGC 6723 are built but NO-GO, with 0 anchors. Validation s4_dr4 is queued on the node (val_s4_all) to remap anchors.
  - Gaia archive: always use the login.

- 2026-12-03 10:45 CET loop tick: val_s4_all done; new DR4 APOGEE anchors for M54 (~210 tagged), M2 (21, Al only), NGC 6723 (6). Populations agent told to rerun production for M54/M2 (M54 Sgr caveat). Node: mem2 NGC 6397 + M22 running. Crowding v3 figure fixes + scan-angle veto pending with xpcluster agent.
- 10:46 CET: populations rerun — M2 GO-thin (21 Al anchors, AUC 0.73; f2P 0.95 conflicts with Milone+17 ~0.6, excluded from hierarchy), M54 NO-GO (APOGEE anchors mostly Sgr, [Fe/H]<-1 cut leaves 17), NGC 6723/M28 NO-GO. Tally 9 GO / 2 caveat / 7 thin / 21 NO-GO.
- 10:49 CET: kinematics amp_all.md rebuilt. 47 Tuc 2P-1P d(sigT/sigR) = -0.44±0.07 (C_UBI -0.27±0.08, bright -0.36±0.11, null bias -0.01). M13 -0.42±0.25 (indicative), others null. NGC 1851/362 empty window (r_J/2 < 4' product start): being fixed. 47 Tuc/M13 nulls going 16 -> 64 mocks. Hierarchy v3 rerun started (hierarchy=='ok' filter).
- 10:53 CET: hierarchy v3 rerun (14 clusters). Pooled 2P-1P d(sigT/sigR): GO mu=-0.178 (-0.254,-0.096); drop 47 Tuc -0.097 (-0.179,-0.022); per-pop: 2P ln r = -0.14 (~2.7σ) w/o 47 Tuc, 1P ~0. Age/mass/[Fe/H] slopes are carried by 47 Tuc (+NGC 6397); not detections. Power: ~35 clusters needed for slope 0.14. agy review running -> review_hier_v3.txt.
- 10:54 CET: 64-mock nulls: 47 Tuc d=-0.44 at ~6.6 empirical sd (null bias -0.001, pull sd 1.09); M13 1.8 sd (3/64 mocks reach it) -> indicative only. NGC 362 window 4.7-8.0 r_h: -0.52±0.51 null; NGC 1851 unusable (32 stars, f2P~0). To do after agy review: hierarchy sensitivity with errors x1.09, NGC 362 added with its window.
- 10:58 CET: agy review_hier_v3.txt: DO NOT QUOTE multi-cluster result. Verified: null_47 calibrates parametric.py not cells.cellfit (so the 47 Tuc 6.6 sd is not for the quoted estimator); cells.py prior bug on ls[1]; 6397 JSON lacks meta. Claimed: d_XP<=d_CUBI 9/9 (p=0.004), the non-47 Tuc signal lives in faint/unanchored stars and the hasf=False clusters, radial windows don't overlap. Kinematics agent: fix prior, cellfit nulls >=100, XP vs C_UBI falsification. Hierarchy: retract the ln r2 2.7σ claim; Δln r target after fixes.
- 11:12 CET loop tick: escaper kill-gate result is in (escapers/killgate_summary.md, agy review done): beyond r_J nothing passes; r_t-r_J stage-2 for NGC 3201/6752 NO-GO at G<16.5 (29/9 stars, no power for a 0.2 f2P difference). Tail chemistry with XP is not feasible without a classifier calibrated to G~17.65. Crowding criterion done (injection validated vs 8043 real pairs; share fig results/share/fig_cstar_criterion.png). Waiting on kinematics recalibration (cellfit nulls, prior fix, XP vs C_UBI). node-12 ssh down (download finished earlier); node-11 load 72.
- 2026-12-03: kinematics/plot_mpop_all.py (dr4_gc_prep/mp_pipeline): per-cluster 1P/2P sigma_R, sigma_T, v_T, sigma_T/sigma_R vs R/r_h (figs/mpop/<slug>.png|pdf, README.md index with pre-recalibration flag) + figs/mpop_summary.png (d(sigT/sigR) 2P-1P, 2-8 r_h). 15 clusters drawn; M55 skipped (data/NGC_6809_M_55/ is empty locally: never pulled from the node; node-11 ssh times out, so not rebuildable now; run node/pull.sh data/NGC_6809_M_55 when ssh is back, then re-run the script). All flagged pre-recalibration: after recalibration write an ISO time to kinematics/RECAL_STAMP and re-run `python -I plot_mpop_all.py` (binned fits auto-refit when cells.py changes; model bands come from the existing results/*_prod_param_free_curves.parquet, only 9 clusters).

- [ ] DR4 S3 download of the 133 remaining MW GCs (prepared 2026-12-03, not launched): jobs and estimates in dr4_gc_prep/mp_pipeline/s3fetch4/ (s3fetch4.sh, s3fetch4b.sh, clusters.csv, estimate.csv). Needs node ssh masters re-opened and precheck; then rsync to mp_pipeline/data/<slug>/ and run the G<17.65 census quick-look to rank PM/XP-viable clusters.

- [ ] 2026-12-03 12:38 CET ω Cen first DR4 DYNAMITE model RUNNING on astro-node-13 (tmux veldist-fitstat, job dr4_full, log $W/logs/dr4_full.log, W=veldist-fitstat): addback config + DR4 Gaia pack cut at 300" (69 bins; 56% of DR4 stars at 120-351" are in oMEGACat), diag chi2, legacy fortran = dynamite-escape-feasibility. Smoke dr4_smoke2 passed. All-GC download s3fetch_allgc running on astro-node-11 (133 GCs, ~67 GB, ~10 h). Populations: C* switch done; lit compare shows 2P is anchor-definition dependent (anchor_def, calib_ok columns; NGC 362 + M12 calib fail). Membership v3: 9 clusters unusable beyond r_J (fix running).
- [ ] 2026-12-03 12:46 CET 47 Tuc XP vs C_UBI offset (-0.41 vs -0.27) under test (review_recal.txt follow-up in kinematics/results_amp/recal.md); hierarchy v4 done (hierarchy/hier_v4.md).

- 03/12/2026, 13:41:20 CET: RGB cut (rgbcut.py) in production; sep/<slug>.png now chromosome-map view (z ~ linear in dCm, same AUC). Kinematics rerun: 47 Tuc Δln(σT/σR) -0.45±0.07 (XP), C_UBI -0.31±0.09, quote -0.4±0.1; tagger sign excess gone (6/9); M4 now null; NGC 2808 f2P systematic ~0.3. oCen f2P 0.24 vs lit ~0.6 (anchor labels overlap 1P clump) -- do not quote.

- 03/12/2026, 13:51:23 CET: membership v4 (_v4/members_v2.parquet): beyond-r_J sigma cap + 12 km/s clamp, SMC rejected (47 Tuc 884k->270k). Inner-ring P corr 1.0000 vs v3 -> kinematics unaffected. Bulge clusters (M22, M54, 6441, 6266, 5927, 6626, 6388) 2.4-41x VB21 inside r_J: field-contaminated until a CMD term exists. SBC tail rings untested.

- 03/12/2026, 17:04:05 CET: oCen DR4 into PRODUCTION setup (gprun/config_stage3): pack $W/dr4prod/input/NGC5139_perstar_dr4_xeast (prod pack + DR4 sharp Gaia per-star rows, 69 bins 27x27). Gold-standard job dr4prod_gold (gprun best model fixed, ml 2.93) launched 16:00 on node-13, est. 8-20 h; compare per-set Laplace chi2 vs gprun 13697. HST/Gaia: 300-351" overlap in both DR3 and DR4 (12% of DR4 stars there matched to HST). Orblib reuse across Gaia packs: NO (projection happens during integration; parset hash ignores apertures). Earlier addback_dr4 run was on the old coarse config - superseded.

- 2026-12-03 17:19 CET: all-GC download at 80/133 (node-11). v4 membership queued on node-11 for the 80 finished GCs (node/queue mem4_*, MAXJ 16); everything runs on the node, no cluster data on the laptop. The rest get queued as their downloads finish. dr4prod_gold (node-13) is integrating its orbit library.

- 2026-12-03 21:45 CET: all-GC download finished (133/133). v4 membership: 75 of 80 OK; 5 failed with no rh/D in clusters.csv (BH_176, Bliss_1, Djorg_1, Djorg_2, ESO280-06). The last 41 GCs are queued; 12 more have no rh and were skipped (ESO452-11, ESO_93-8, Kim_3, Ko_1, Ko_2, Mercer_5, Munoz_1, Pfleiderer_2, Ryu_059, Ryu_879, Segue_3, VVV_CL002).

- 2026-12-03 22:55 CET: membership bug found by the VB21 QA (all_clusters_v4.csv, run on node, VB21 catalogues for all 170 GCs now on node): sparse/distant clusters got NO P in the core because every geometric ring < 300 stars was skipped (27 clusters had zero VB21 matches with P; 91 of 116 new clusters had skipped rings). Fix in membership.py: rings merged outward to >= 300 stars (r_J kept unless the ring inside it is still sparse); dense clusters unchanged (self-check). 91 reruns queued as mem4m_* into the same _v4 dirs; rerun the QA (MEM_TAG=_v4 run_all.py --qa-only) after. DR4 gold per-set: veldist 522.6, hst_pm 10114.7, lvm 1756.2, gaia_pm 2176.6 (kin 14570.1); gprun breakdown running (dr4sets2, node-13).

- 2026-12-03 23:20 CET: per-set at the gprun best parameters (Laplace; LVM diag): MUSE 522.6 vs 511.9 (DR4 pack vs gprun), HST 10114.7 vs 10035.3, LVM 1756.2 vs 1766.1, Gaia 2176.6 (DR4, 69 bins) vs 1383.6 (DR3, 149 bins; different data, not comparable). Non-Gaia sets +80 with DR4 Gaia at fixed parameters. Membership QA v4 after the ring-merge rerun: 139 ok, 0 zero-match clusters, median corr with VB21 0.88 where member excess <= 5x (108 clusters); 31 clusters with > 5x excess (bulge/Sgr/low-latitude field contamination, no CMD term): NGC 6528, Terzan 9, NGC 6441, Terzan 1, 6, 10, Liller 1, NGC 6316, ... -> exclude from science until a CMD/parallax-distance term exists.

- 2026-12-03 23:45 CET: wCen DR4 MGE redo started (user decisions: membership via gaia_dr4/analysis/membership_v2.py --field35; no blending cut on astrometric counts; exact per-star DYNAMITE fits only AFTER the new MGE). Prod mge.ecsv == numdens mge/products/mge_direct_refit.ecsv. Node-11: NGC_5139 added to dr4_gc/data/clusters.csv (R 1.9 deg), s3fetch_wcen running (cone+aux); membership_v2.py now takes WCEN_ROOT/WCEN_CONE/WCEN_RMAX/WCEN_TAG (rings 60->72->86->106'), pushed with error_scale and field_3p5_5 inputs to dr4_gc/research/omegaCen/gaia_dr4. Agent: crowding->astrometric-quality metric (gaia_dr4/results/astro_crowding). Inventory: numdens/mge/docs/DR4_REDO_INVENTORY.md.

- 2026-12-04 00:05 CET: astro-crowding study done (gaia_dr4/results/astro_crowding/REPORT.md): CF error inflation is weak (s 1.11->1.30 over Sigma20" 2500-8000) and the per-star law does NOT beat the existing ring law s_CF(G, Sigma_ring) held-out (F3: ring law flatter); keep the ring law, no XP blending cut for astrometry; the real gap is non-Gaussian tails (1.0-1.2% beyond 3 sigma; 2-component kernel f~0.2, w~1.5) and AGIS s(G) mis-scaling with density (robust width 0.7-0.8 in mid density). astro_crowding_final.py/_laws.py are not standalone (exec'd snippets). wcen_mem (membership_v2 --field35, 1.9 deg DR4 cone, rings to 106') running on node-11 since 23:04 UTC.

- 2026-12-04 00:15 CET: dr4prod model-vs-data figures in experiments/fitstat/work/dr4prod_plots (pack copy work/dr4prod_pack): at fixed gprun parameters the DR4 pack shows the known mismatches: model too radially anisotropic in the Gaia field (data sigma_T/sigma_R rises to 1.05-1.12 beyond 1000", model ~0.99; Gaia d sigma_R median -0.90 km/s), centre too cold (HST/MUSE +1 km/s inside 100"), model sigma_LOS 1-1.5 km/s high in 100-300" MUSE, double-lobed model centre persists with the 27k-orbit library. r10_aniso.py: R10_LABEL / R10_LEGLOC env overrides (label precedence bug fixed).

- 2026-12-04 02:55 CET: wCen DR4 membership to 106' done on node-11 (membership_v3_dr4wide, 170 min; 1.19M stars with P). Inside 60' identical to the local v3 (corr(P)=1.0000 in all radial bins, sum P equal to 1 star, max|dP| 0.04). Beyond 60' no field swallowing: sigma 0.06-0.15 mas/yr, fc <= 0.006; sum P 356 (60-72'), 168 (72-86'), 263 (86-106'; N(P>0.9) only 21 -> mostly low-P field leakage, treat 86-106' counts as an upper limit). DR4 MGE builder waits on the user's level-tie decision (VB21-DR3 tie recommended vs JWST tie).

- 2026-12-04 10:00 CET: DR4 MGE inputs built on node-11 (VB21 tie; numdens/mge/products/dr4_inputs) and two K=0 run_final fits (products/dr4_fit/fit_dr4_vb21tie*.npz; not installed): radial data fit fine (Gaia sector chi2/pt 1.04 on 311 pts vs Refit 0.89 on 270; 20-80' table 1.84 vs 1.63; JWST unchanged), but DR4 Gaia shape bins are flatter at 245-423" (b/a 0.775/0.846 vs DR3 0.871 at 434") and with smaller errors; the fit hits the q >= cos 40 deg floor (i_min 40.00 vs Refit 32.9) with Gaia shape chi2 32/5 (all bins) or 19/4 (R >= 400", products/dr4_inputs_shape400) and HST shape chi2 9.4/6.3 vs 2.7. Decision needed on the DR4 shape bins (inner crowding bias vs real flattening; error scaling).

- [ ] 2026-12-06 replicas: libraries built (22.8 h; box chunk c0 is the slow one). goldrep crashed in the intrinsic-mass step: DYNAMITE get_model_from_parset uses np.allclose, so a 1e-6-perturbed retune row matches its source row and mass_radmass is written into the source orblib dir (absent in the copy). Fix: symlink noise/<rep>/models/<src orblib> -> new orblib, then experiments/fitstat/noise_finish.py (jobs/goldrep_fix.sh). update_model_table also strips tube_done/box_done through the symlink (noise_finish re-touches). s1rep got the symlink before its mass step and finished normally. Solves running 2026-12-06 22:41 UTC; replicas.sh dies at wait p2, so run the set comparison by hand.
- [x] 2026-12-07 replicas done: HST library-realisation scatter ~175 per pair (s1rep-s1 +101, goldrep-gold -227); stretch-gold remainder ~290 after cell width is ~1.7 sigma, Gaia gap is pure noise. Stretch accepted pending implementation: pin LVM hist, correct cell-width term (docs/ml-reuse-investigation.md).
- [ ] Implement production data stretch (LVM pinned; cell-width/Sheppard correction or quoted 0.24% Y bias); more replicas (>=4) if the noise scale needs to be quoted.

- [ ] 2026-12-07 GRID PREP (items 4-8 of the global plan; user "do these"). Node-11, tmux veldist-fitstat:
  - (4) Sharpened solves first failed: no feasible start. Sharpened rows leave stars with p_s <= 0 at uniform weights
    (HST 32/30, Gaia 2/1 in 005/008; for 23 HST stars no orbit gives p > 0: work/sharp_feasibility.py). Fix in
    direct_exact.py: `fallback` command = union over the compared libraries of those stars (fb_imbh.npz: 32 HST at
    aperture R 41-333", 2 Gaia at 1160-1356"; none inside 30"), passed to every solve (--fallback, --fallback-rows us =
    their unsharpened rows); the start is repaired locally (Problem.repair: lift the best orbit per infeasible star,
    ~100 stars, 2-3 rounds) instead of mixing in uniform weights. Job shf (sharp_005/008.npz, split *_dxs_p1.npz):
    compare Delta with dxc (-9 total, -199 R<30").
    2026-12-07 later: shf/gxlane/s1-lane sharpened solves stalled at F ~4e13 (vs ~1.9e7): repair adds ~13% of the mass
    (intrinsic term 3.7e4 -> 3.5e7), then the --start-gap 20000 lift moved ~40% of the mass toward uniform (intrinsic
    up to 1e20). Guard added (lift kept only if it costs <= start_gap); shf2/gxlane2/mmsh2 relaunched cold-mu (slow:
    F 4e8 at 30 min). Before quoting any sharpened Delta: how much of it sits on the ~100 repaired stars (a different
    set per library). Unsharpened mm10/mm32 barrier still not centred at mu ~4 after 100+ min: solver speed (8) binds.
  - RL toy (Gemini's Richardson-Lucy Gaussian basis; work/rl_toy.py, node job rltoy3, dense barrier): HST errors,
    argmin s minus exact: flat -0.004/+0.017, sharp +0.011/+0.022, RL(0.4-0.5h, 10 it) +0.046..+0.060 (seeds 3/4);
    Delta F(1.05-1.00) exact 13.8/4.0, flat 5.9/0.0, sharp 1.6/-0.1, RL 24-28/-0.4. RL as configured is the worst.
    Toy caveat: orbit sd 2-10 km/s < h 7.2 (under-resolved); errors x0.25 there: flat/sharp fail (-0.44/-0.28).
  - Realistic-width toy (orbit sd 8-30 km/s, |mean| < 40; 8 seeds 11-18, proto/toy_wide/, job toywide), HST errors,
    argmin s minus exact on the 6 seeds with an interior minimum: flat -0.0145 -0.0088 +0.0021 -0.0025 -0.0136 -0.0086
    (mean -0.008), sharp -0.0007 +0.0004 +0.0046 +0.0001 -0.0011 -0.0008; Delta F(1.05-1.00) errors vs exact: flat
    1.1-6.2, sharp 0.0-1.7. => sharpened rows are accurate when orbits are resolved; flat is biased (~1.6% in M/L) and
    shifts Delta F by several units. Sharpening stays; the open problem is its domain (feasible start) and solver speed.
    NEEDS USER CALL for the grid: the fallback is a data rule that
    depends on the library set (no data-only rule reproduces it); alternatives: unsharpened rows for those stars always
    (list from a reference library), or a larger physical floor f.
  - (5) Matched M/L pair m10_ml288/m32_ml288: jobs mm10/mm32 (capture, stars sharp+us, unsharpened solves dx_*_c),
    mmsh (fallback fb_ml288 + sharpened solves). Outer HST (R>30") Delta should vanish if the +190 was nuisance mismatch.
  - (6) direct_exact.py: capture --quad-tag (quadratic rows of a stretched config on the cached library), stars
    records per-set stretch + jacobian, solve/eval --quad, outputs F_cmp = F + jacobian. Exact gold test = job gxcap
    (caches cache_s1, cache_gold; quad_s276, stars_s276) + gxlane (s1 x {s1000, s276} through exact_lane.sh, gold solve,
    fb_gx.npz positive-part fallback; prints s276-s1 vs gold-s1).
  - (7) experiments/fitstat/exact_lane.sh (new; pattern of regrid_lane.sh): per library build/capture once, per
    stretch requad + stars + barrier solve warm-started along the stretch chain, cache removed at the end. Existing
    drivers: regrid_lane.sh (lanes), gp_run.py (DYNAMITE GP), dr4_gc node queue (submit.sh/worker.sh, MAXJ). Gaps: no
    all_models write; per-stretch requad = full library read (~17 min; LVM GH rows from captured LVM histograms would
    remove it); stretched packs come from the laptop (ml_stretch_export + c3_hst_terms build + ml_stretch_pack) per S,
    so the grid should use a FIXED S list (libraries at one reference ml, Upsilon only by stretch) and prebuilt packs.
    DYNAMITE np.allclose parset lookup: patched to rtol 1e-12, atol 0 in the LOCAL fork (dynamite-fitstat
    model.py:531, 1234; uncommitted); checked: every row of gprun (91) and regrid (74) all_models still maps to itself.
    Node worktree dynamite-6aa90a7 is NOT patched.
  - (8) Speed: only the warm-start chain (exact_lane) exists; preconditioner untouched.
