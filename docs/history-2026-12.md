# History, 2026-12 (moved verbatim from TASKS.md on 2026-12-16)

Long narrative blocks from TASKS.md lines 6-283: dynamite-turbo v3 audit (12-13), fitstat row accuracy / solver diagnosis (12-08), DR4 MP status notes (12-02). Nothing edited. Several statements here are superseded (see docs/handover-2026-12-16/07-priorities.md), notably the 12-08 "paper 1 must solve M/L rescaling" line.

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

