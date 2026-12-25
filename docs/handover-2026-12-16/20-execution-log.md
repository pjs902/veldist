# 20 — Execution log: tracks 1–4 (started 2026-12-17 ~12:50 UTC)

User approval (2026-12-17 08:49 local): proceed with all tracks as recommended; compare LVM and RVS closely and drop LVM
if RVS is strictly better; principled fixes only; make DPRKN8 work, validate it carefully, show correctness and speed
plots; Grid v3 target ~250 models. Recommended defaults adopted: D = 5.494 kpc, Gaia r > 300″, `blended == 0`, per-dataset
LOS v_sys fit with perspective correction, canonical MGE pinned, Grid v3 7-D unless the Option-B A/B shows a clear win,
log10 M_BH floor 2.0.

## Corrections to the 2026-12-17 scan (found during recon)
- The dynamite branches turbo-round, turbo-fixes, production-v3 and production-v3-kl **are** pushed to pjs902/dynamite
  (`git ls-remote`). The scan's "not tracked on origin" was wrong.
- The `escape_feasibility` block in `grid_v3/config_draft.yaml` does **not** impose a hard cut under production code:
  only `feature/escape-feasibility` (d8cd10d) implements it in `BayesOptGenerator`; production-v3-kl never reads the key.
  It is dead config and will be removed, not "fixed".

## Report files
- 21 — regulariser audit, Gaia diagonal-vs-exact diagnosis, σ_mc under KL
- 22 — production code consolidation (dynamite feature/production, escape term, small fixes, A7 mirror)
- 23 — LVM vs RVS comparison and data pack v2
- 24 — elliptical DR4 HST add-back results
- 25 — DPRKN8 integrator validation (correctness and speed plots)
- 26 — Option-B A/B and Grid v3 design

## Node actions (UTC)
- 12:48 killed `t3_best_leg4242` (node 12, PIDs 3031157/2997560/2997547; exit 143). Reason: Grid v3 is single-code, so the
  52 legacy rows are not reused; legacy→turbo already bounded (−112 ± 638, best legacy rank 70).
- 12:55 six track agents started (regulariser/Gaia/σ_mc; production code; LVM-vs-RVS + pack v2; elliptical add-back;
  DPRKN8; Option-B + Grid v3 design). Relaunched on Gemini 4 Neon at 12:57. Agents prepare and read; the main session
  runs every node launch/kill after the astronodes precheck.
- 12:59 added user directive on Gaia DR4 (PM + RVS) membership selection, tidal radius r_t, and excluding tidal
  disruption/disturbances from Gaia kinematics and the MGE (assigned to Track 3, flagged to Track 1 for the Gaia
  +12.6k radial breakdown and Track 4 for Option-B r_t / logrmax consistency).
- 13:01 launched `audreg_score_saved_n13` (node 13; 60 GB, 16 c; load 102/192, 1199 GB free) and `ps_rep_retry4_n12`
  (node 12; 150 GB, 48 c; load 63/192, 1267 GB free) for Track 1.
- 13:06 launched `audreg_cert_cf01_n12` (node 12; 55 GB, 16 c), `audreg_cert_m701_n13` (node 13; 55 GB, 16 c), and
  `gaia_hst_decomp_n13` (node 13; 35 GB, 12 c) for Track 1 (Task 2 synthetic selftest passed 7/7 vs Lawson–Hanson).
- 13:07 launched `optb_regen_n12` (node 12; 1 GB, 1 c, ~2 min) for Track 4 (Option-B single-provenance template).
- 13:08 launched `t3_packv2_audit_n13` (node 13; 4 GB, 4 c, ~2–3 min) for Track 3 (LVM vs RVS + Gaia DR4 membership &
  tidal-radius audit + MUSE e_RVel check).
- 13:09 launched `rerun_kl10_p1_n12` (node 12; 65 GB, 16 c) and `rerun_kl10_p2_n13` (node 13; 65 GB, 16 c) for Track 1
  (Task 4: 16 rerun_top + top-5 libraries re-solved with KL λ=10 via v3kl).
- 13:10 launched `addback_p1a_n13` (node 13; 4 GB, 1 c, ~2–4 min) for HST Add-back Modeler (Gates 1–3; Gate 1 passed
  locally to 4.5e-15 mas/yr).
- 13:15 **Track 4 COMPLETE** (`26-optionb-gridv3-design.md`, veldist `cbde340`):
  - Option-B template regenerated from one script (`optb_regen2_n12` exit 0; `r_t=3121"`, SB `[5",2000"]`, 6 Gaussians, `extraM=17.29%`, `core10=1.37%`, `max|df_U|=3.86%`).
  - `log10 rscale-sbh` kept `[-0.3, 0.5]`; `log10 M_BH` `[2.0, 5.0]`; `log10 mscale-sbh` `[-0.3, 1.0]`; `ml` `[2.1, 3.4]`.
  - Grid v3 driver (`grid_v3_driver.py`): Fixed-Noise Basin-Targeted BAPE (`252 = 21x12`: 48 Sobol + 72 T=2000 + 120 T=1000 + 12 verify/replicas; no escape cut, no pocoMC; beats BayesOpt+TR by 1.8x in basin epistemic SD: 299 vs 539).
  - Option-B A/B (`optb_ab_n12`, 64 c, 75 GB, ~3–4.5 h) queued pending `$W/dynamite-prod` (Track 2) + Track-1/Track-3 verdicts.
- 13:16 launched `build_dynprod_n12` (node 12; 4 GB, 4 c, ~3–5 min) for Track 2 (builds `$W/dynamite-prod` `cd92a19`
  + runs dev tests, `dynamite_analysis-prod` `14d36ef` tests, `posterior_kappa` tests, fixed `seg_byte_check.py`).
  Noted 114 `*.dens.npz` caches (204.19 GiB) to clean up after active `audit_reg`/`rerun_kl` jobs finish.
- 13:21 **`audreg_score_saved_n13` EXIT 0 — REPRODUCTION GATE PASS (+0.0):**
  - `prod_col003`: 549,183 vs 554,663 → Δ = −5,480 (HST −3,004, Gaia −2,262; reg 16,422 / 22,677).
  - `fix1b_col003`: 526,183 vs 526,304 → Δ = −121 (HST +2,291, Gaia −2,201; reg 4,152 / 4,253).
  - `fix1b_flat1`: 525,315 vs 525,471 → Δ = −156 (HST +2,244, Gaia −2,191; reg 48 / 48).
  - Decisive isolation: switching ONLY intrinsic mass rows (`prod` → `fix1b`) swings HST by +5,295 and removes the
    ridge asymmetry; regulariser (`col003` vs `flat1`) shifts Δ by only −35.
- 13:21 **`addback_p1a_n13` EXIT 0:** elliptical add-back strongly detected (`q_k ≈ 0.856–0.867`, `PA_k ≈ 112–115°`,
  `Δ(2lnL) = +130 to +205`).
- 13:31 killed `audreg_701` (node 12, PIDs 2997605/2997593) after `audreg_cert_m701_n13` validated 3/3 (`prod_col003`
  187 s, `fix1b_col003` 250 s vs 3.0 h, `fix1b_flat1` 207 s vs 6.7 h = 116× faster; all `supp_symdiff=0`, `gap<=6e-14`,
  `d_kinchi2<=0.001`).
- 13:31 **Track 2 COMPLETE** (`22-production-code.md`, veldist `c4a1bb8`):
  - `pjs902/dynamite` `feature/production` (`cd92a19`) built in `$W/dynamite-prod` (7 Fortran exes + `libfast_orblib.so`, 81 tests pass; optional `fix1b` matches `ab_gram_study` to `1e-13`; all 5 Option-B α=0 infil files byte-identical).
  - `pjs902/dynamite_analysis` `feature/production` (`14d36ef`) cloned in `$W/dynamite_analysis-prod` (complete escape potential incl. `MassSegregationMGE` + raise on unknown; log-r occupancy fix; 76 tests pass).
  - `posterior_kappa.py` candidate-cap fix (13/13 tests); 148 node scripts/small JSONs mirrored to `veldist` (A7 clean).
- 13:34 **Track 3 Audit COMPLETE** (`23-lvm-rvs-pack-v2.md`, veldist `0ff1a6f`, 4 figs):
  - **DROP LVM** (107/107 bins overlap RVS with median 40.2% G_RP flux share; LVM shot-noise regression fails with slope 0.37±0.28 + unexplained +4.6 (km/s)^2 floor; zero dispersion constraint; RVS median bin χ² = 30.8 = 1.18/cell).
  - **Gaia DR4 tidal radius:** 5.8σ detection of outer isophote re-flattening & +20° twist beyond 2,500″ (`b/a = 0.835 ± 0.029`, PA `125°`) + slope break beyond 2,800″ → impose `R_eq = 2,400″` (40′) + `P > 0.9` + `RVS_MIN_STARS = 25` on RVS (Gaia PM already ends at 2,406″ and is 99.95% pure AGIS; MGE `dr4_floor2` has 0.27% light beyond 2,400″).
- 13:35 **HST Elliptical Add-back Gates 3/4/5/7/repro PASS** (`addback_p2_n13`, `addback_repro16b_n13`):
  - Primary DR4 AGIS + inner CF (<180″, free CF offset): `q_k = 0.8504 ± 0.0113`, `PA_k = 108.64 ± 2.27°`, `Δ(2lnL) = +164.4`, 8-fold CV `+202.1`. Pinwheel `m=2` drops from **10.6σ → 0.1σ**. Gate 7 AGIS tie `-0.09 ± 0.12 km/s`.
- 13:35 launched `dprkn8_b1_n12` (node 12; 16 c, 4 GB, ~15–20 min; Test 2a analytic already passed locally), `t3_packv2_build_n13` (node 13; 4 c, 4 GB, ~15–20 min, `RVS_MIN_STARS=25`), `addback_mocks_n13` (node 13; 8 c, 4 GB, ~45 s), `addback_veldist_n13` (node 13; 16 c, 48 GB, ~55 min; full 1,406-bin HST refit).
- 13:36 **`addback_mocks_n13` EXIT 0 — Gate 2 PASS:** 100 elliptical mocks (`q_k` bias `-0.00043`, 68% cov `0.63`; `PA_k` bias `+0.33°`, cov `0.69`; median cov `0.66`); circular null test `q_k = 0.9971 ± 0.0170`.
- 14:11 **`t3_packv2_build2_n13` EXIT 0 — `CHECK_PACK_V2 PASS`:** `$W/dr4std/pack_v2/` built (14 files + `MANIFEST.ecsv`, LVM dropped; RVS 17 bins/1,525 stars `R in [360",2400"]`, `P>=0.9`, `N>=25`, `vmean=-0.015 km/s`, `1.6°` from PA 104.3°; MUSE 166 bins/24,925 stars `vmean=-0.037 km/s`, `1.7°` from PA 104.3°; row sums `1.000000`, `PSF=0`). Launched `t3_packv2_rescore_n13` (node 13; 16 c, 16 GB, ~20–30 min).
- 14:25 **`gaia_hst_decomp_v2_n13` EXIT 0 — GAIA +12.6k ROOT CAUSE NAILED (Track 1 Task 3 COMPLETE):**
  - NOT tidal bins, NOT a bug, NOT floor/zero-star/SB-leak. 101% of +12,598 (`004_004 - 016_010`) and 96% of +9,915 (`007_001 - 016_010`) come from the innermost 13 Gaia bins ($R=350''\text{–}700''$), 95% in non-floored mid-core/wing cells.
  - Cause: `veldist` exports marginal `(p84-p16)/2` of a spatially smoothed 2D posterior, shrinking per-cell variance **10–43× below independent multinomial $h/N$** (med $N\sigma^2/h = 0.036$ Gaia wings, $0.020$ HST wings). Inner Gaia (2× hotter, 4× more active cells) gets amplified **31.4×** (+429 exact → +13,485 diag), swamping outer Gaia (−312 exact × 4.8 → −1,512) and inverting the sign. Same wing shrinkage in HST flips `004_004 - 016_010`.
  - Principled zero-knob fix (pending user approval): floor exported `PM_2dhist_sigma` at $\max(\sigma_{\rm veldist}, \sqrt{\max(h, 1/N)/N})$ (moves Gaia slope vs exact from inverted to `+0.96`, fixes inner-vs-outer and wing-vs-peak distortion, brings $\kappa \sim 1$).
- 14:25 Task 5 wave 1 DONE (`b012_s4244` +30.6, `b012_s4246` +122.2) → 5-seed M/L-perturbed $\sigma_{\rm mc}$ at `012_002` = **201.3**.
- 14:41 **Real solver bug caught & fixed in `_AdmmPolish._attempt` (`0de7c1c:weight_solvers.py:894-918`):** bulk-adding
  all `lam < 0` violating orbits at once made `P_{S_new}` numerically rank-deficient under weak KL (`ridge_shift ~ 1e-12..1e-16`),
  failing `dpotrf` on Round 2 (`cf01` `fix1b_flat1` & `m701` `prod_rad1`). Principled fix: Cauchy interlacing backtracking
  (sort most-negative `lam` first, halve `k -> k//2 -> ... -> 0` on `dpotrf` failure; 8/8 selftest incl. `weak_collinear`).
  Resumed `audreg_cert_cf01_v3_n12` (node 12) & `audreg_cert_m701_v2_n13` (node 13); instructed Track 2 to port to
  `pjs902/dynamite` `feature/production`.
- 14:53 **HST Elliptical DR4 Add-back COMPLETE** (`24-elliptical-addback.md`, 4 figs; `addback_veldist_n13` 75.6 min on 16 c):
  - All Gates 1–7 PASS: `dr4_elliptical_v1` (`q_k=0.8504±0.0113`, `PA_k=108.64±2.27°`, `s=0.1287 mas/yr`), pinwheel `m=2` `10.0σ → 0.1σ`, Gate 7 AGIS tie `-0.09±0.12 km/s`, `R<30″` cost `0.24%` of IMBH signal.
  - 1,406-bin HST pack (610,821 stars, byte-identical `aperture.dat`/`bins.dat`, `dynamite_frame --check` consistent, `dm1/dm2` RMS `0.69/0.59 km/s`, `ds1/ds2` RMS `0.024/0.025 km/s`) staged at `$W/dr4std/pack_v2/hst/`. Instructed Track 3 to assemble full Pack v2 once `t3_packv2_rescore_n13` finishes.
- 14:54 **DPRKN8 Test 2b PASS & Test 2c integrations done:** IMBH-skimming box (`min_r=2.1e-4"`) Dense76 `max_err_E_dense = 2.72e-4` (81× tighter than DOP853 `2.22e-2`, 160× tighter than Hermite `4.34e-2`) in fewer `nfcn` (77k vs 87k); T1x 48/48 integrations done (`0` retries vs `154`, 20–200× tighter `|dE|`, 1.3–2.1× fewer `nfcn` on boxes). `fig02` & `fig03` generated.
- 14:55 launched `dprkn8_b1fin_n12` (node 12; 1 c, 2 GB, ~2 min; T1x analysis + E15 split), `dprkn8_b2_012_n12` (node 12; 28 c, 55 GB, ~2.5 h; 3 seeds × {DOP853, DPRKN8} ABBAAB on `012_002`), `dprkn8_b2_m06_n13` (node 13; 28 c, 55 GB, ~2.5 h; same on `m06`).
- 14:55 **`test_polish_n12` EXIT 0 — `$W/dynamite-prod` @ `5728c59` verified** (**52 passed** in 61.5 s incl. Cauchy interlacing backtracking + periodic polish; Report 22 updated, veldist `42591e9`).
- 15:02 **`dprkn8_b1fin_n12` EXIT 0 — Test 2c (T1x) + E15 split COMPLETE (`fig04_t1x_observables.png`):**
  - Observable parity (`CODE/NOISE_DOP` bundle / coherent): LOSVD `1.12/1.32`, PM `1.12/1.34`, qgrid `1.10/1.23`, `DOP_new vs 0de7c1c = 0.00`.
  - DPRKN8 lowers trajectory noise (`NOISE_RKN/NOISE_DOP`) by **16–25%** (`0.84 / 0.79 / 0.75`), cuts inner-tube secular energy drift **100×** (`~2e-5`), **0 retries** vs **154** for DOP853.
  - E15 Box direct split: sampling+histogramming is only 4.0% (DOP853) / 6.6% (DPRKN8); **1.28×** CPU speedup, **1.64×** `nfcn` reduction. Batch 2 (`012_002` & `m06`, 3 seeds ABBAAB) running on 28 c each.
- 15:12 **User directives:**
  1. A/B test the zero-knob multinomial σ floor (`max(σ_veldist, sqrt(max(h, 1/N)/N))`) across all 4 `veldist` datasets (HST PM, Gaia PM, MUSE, RVS) — assigned to Track 1 (scoring + full NNLS re-solve A/B on `cf01`/`007_001` & 6 κ models + plots).
  2. Verify DPRKN8 is genuinely faster in wall & CPU time and hunt for any remaining exact/principled speedups — flagged to DPRKN8 agent + spawned dedicated Performance Engineer (`27-remaining-speedups.md`) to profile `$W/dynamite-prod` @ `5728c59` and `feature/dprkn8` across Fortran integration, NNLS/Gram/I/O, compiler flags, and batch scheduling.
- 15:17 launched Multinomial-Floor A/B Parts 1 & 2A on astro-node-11 (load 119/192, 581 GB free → 481 GB free):
  `mfloor_score6_n11` (12 c, 35 GB; scoring-only A/B on 6 κ models) and `mfloor_pair_a_n11` (16 c, 65 GB; full KL λ=10
  NNLS re-solve A/B on `cf01` & `007_001`). Holding Part 2B (`mfloor_kappa5`) until node-11/12/13 frees slots.
- 15:19 **User aggressive hill-climb directive (zero accuracy loss):**
  - Focused Performance Engineer (`70af886e`, Report 27) 100% on Fortran integrator + `bin_orbit`/`qgrid_store` + `ip_accel` + compiler/SIMD + RKN10/12/`free65`/lazy-dense hill-climbing.
  - Spawned dedicated NNLS & Solver Engineer (`Report 28`) to aggressively hill-climb NNLS/Gram/I/O across diverse exact-KKT algorithms: matrix-free SpMV + working-set active-set polish (avoiding 45k×45k Gram & Cholesky!), KL change-of-variables conditioning (`u = w/sqrt(p)`), Ruiz equilibration, Cholesky-free SPG/FISTA/BPP + polish, MKL sparse BLAS, `/dev/shm` streaming, and batch thread tuning.
- 15:21 User confirmed C++ / Rust + BLAS / Intel MKL rewrites are in scope for both the integrator/binning hill-climber (`70af886e`) and NNLS/solver hill-climber (`9419bad3`) — relayed to both engineers.
- 15:26 **LOS-only Pack v2 `012_002` diff:** `kinchi2 = 550,646.19` vs `553,257.75` (`Δ = −2,611.57`, i.e., **−724.5 beyond dropping LVM's 1,887.06**).
- 15:27 launched `t3_packv2_full_rescore_n13` (node 13; 16 c, 52 GB; swaps in elliptical HST pack + Gate 7.8 `012_002` diff), `nnls_step0_012_n13` (node 13; 16 c, 60 GB; Step-0 baseline profile of `$W/dynamite-prod` @ `5728c59` + exact Gram caches for C++20/MKL Track A & B NNLS hill-climb), and `mfloor_kappa5_n11` (node 11; 16 c, 65 GB; Multinomial-Floor A/B Part 2B).
- 15:38 **Pack v2 LOS-only per-dataset breakdown on `012_002` — EVERY surviving set improved:** `rvs` `1,386 → 964` (−422.4), `veldist` (MUSE) `4,434 → 4,387` (−46.6), untouched `gaia_pm` `53,329 → 53,101` (−228.1, freed from LVM pull), untouched `hst_pm` `493,099 → 492,943` (−155.9), `lvm` dropped (−1,887.1); total `kinchi2` `553,258 → 550,646` (−2,611.6). Elliptical DR4 HST pack swapped into `$W/dr4std/pack_v2/` (`CHECK_PACK_V2 PASS`); Gate 7.8 `012_002` re-solve now running.
- 15:44 **Fortran Hill-Climb Round 0 Flamegraph COMPLETE** (`perf_fort_prof3_n12`, exit 0; `perf_scan/figs/fig01_round0_flamegraph.png`):
  - Grid v1 LVM `PSF=1.0` was **20–32%** of all tube/outer-box CPU (eliminated free by Grid v3 `PSF=0` + dropping LVM).
  - Under Grid v3 (`PSF=0`, DPRKN8), `bin_orbit` is **60–72% of Tube CPU** and **23–55% of Box CPU**; **44% of inner-orbit `hist` time** is pure wasted scans of Gaia ($r>300''$)/RVS ($r>360''$) central holes (`bin_order==0`); `integrator_find_orbtype` spends 67% of its time computing unused $\Omega=0$ `moments2`.
  - Round 1 in prep: exact `bin_orbit` hole-skip/8-mirror/dead-code + C++20 AVX-512 8-lane SIMT `ip_accel`/DPRKN8 + Intel `ifx`/`ifort`.
- 15:56 **Task 5 COMPLETE (`ps_rep_retry4_n12`, exit 0):** all 9/9 basin M/L-perturbed replicas done — `b012` 5-seed SD = **201.3** (4 dof), `m005` SD = **53.7** (1 dof), `m016` SD = **95.2** (1 dof) → **pooled $\sigma_{\rm mc} = 170.3$ (6 dof)**.
- 15:57 resumed `audreg_cert_m701_v3_n12` (node 12; fixed `gap_lin` roundoff term) and `rerun_kl10_p1_v2_n12` / `rerun_kl10_p2_v2_n13` (upgraded from old `v3kl` to hardened `$W/dynamite-prod` `5728c59`). `perf_r1a3_n12` exited 0 (`r1a_force_ode.json`).
- 15:58 **Fortran/C++ Hill-Climb Round 1A LANDED — HUGE WIN (`perf_r1a3_n12`, `perf_scan/figs/fig02_r1a_force_ode_speedup.png`):**
  - `ip_accel` (`EXACT`, max rel err **`5.8e-16` = 3 ULPs**): Fortran `308.2 ns` → C++20 AVX2 scalar `116.9 ns` (`2.64×`) → **C++20 AVX-512 8-lane Layout C `82.3 ns` (`3.74×` faster)**.
  - Real-orbit pure ODE (`012_002` E05/E15/E25 tube & box): **C++20 8-lane AVX-512 SIMT `DPRKN8` (`FREE76`) is `2.34×–2.76×` faster than Fortran `DPRKN8` (`~4×–6×` faster pure ODE than production `DOP853`!)** with identical endpoint & dense `max|dE/E|`.
  - Launched Round 1B (`perf_r1b_n12`, node 12, 2 c, 2 GB, ~4–5 min: 100% SHA-256 bit-identical AVX-512 `bin_orbit` + `qgrid` + hole-skip + zero-copy).
- 16:18 **Fortran/C++ Hill-Climb Round 1B & Round 2 LANDED (`fig03_r1b_bin_orbit_speedup.png`, `fig04_r2_layout_rkn_shootout.png`):**
  - Round 1B (`fast_bin_orbit.cpp`, 100% EXACT): **7/7 shells** (E05/E15/E25 tube & box + PSF=1.0 hybrid) passed **100% byte-for-byte SHA-256 identity** on `losvd`, `pm`, `orbclass`, and `quadrant_light` (`0.0` diff); full `orblib_new_mirror` ALREADY `1.48×–1.95×` faster than `DOP853` before fusing SIMT8 ODE.
  - Round 2 AoSoA `Layout D+pf` (32 AVX-512 512-bit FMAs + dual accumulators + prefetch): `ip_accel_vec8 = 77.15 ns/call` (**`4.00×`** faster than Fortran `308 ns` at **`5.31e-16` parity = 2.4 ULPs**); pure ODE `DPRKN8-FREE76` hits **`3.14×–3.87×` faster than Fortran `DPRKN8`** (`box_E15`: `59 ns/eval`, **`~7.5×` faster than production `DOP853` pure ODE!**).
  - RKN order Pareto proven on $C^2$ spline: `DPRKN8-FREE76` dominates 6/6 shells over both `DPRKN6` and `DPRKN12`. Round 3 (FUSED `Layout D+pf` + SIMT8 `DPRKN8-FREE76` + upgraded AVX-512 `bin_orbit` + OpenMP `ip_setup_grid`) in prep!
- `audreg_cf01` (node 11) left running until `cf01` `fix1b_flat1` validates. as cross-checks until the certified-solver rerun
  reproduces their three finished variants.
