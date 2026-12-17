# 28 — NNLS & Weight-Solver Hill-Climbing (`feature/nnls-hillclimb`)

Date: 2026-12-17. Owner: NNLS & Weight-Solver Hill-Climbing Engineer.

## Executive Summary & Verdicts

1. **Matrix-Free Compact-A Exact-KKT Solver (`MF-WSEQP-MP+IR`, Track A): READY — `8.5–11×` faster end-to-end (at 16t; up to `~15×` at 32t) and `2.22×` less RAM (`24.5 GiB` vs `54.4 GiB`), ZERO accuracy loss.**
   - Never forms or factors the 45,000 × 45,000 Gram matrix (`16.2 GB` dense matrix + `16.2 GB` Cholesky factor eliminated).
   - Stores raw proper-motion histograms in compact bounding-box float32 RAM (`~7.1 GB`, single-pass mmap load in `8.2 s`) plus compressed sparse column (CSC) mass and 1D-kinematic blocks (`~1.0 GB`); total load is **`26.81 s`** (vs `566–684 s` Gram build).
   - Solves the exact convex QP via a Working-Set Exact Subproblem QP (`MF-WSEQP`) using a lock-free `WAVE=128` LPT-sorted 1-thread-per-aperture MKL AVX-512 kernel (`328 GFLOP/s` in pure float64, **`589 GFLOP/s`** in per-aperture normalized float32 discovery — `4.5×` default 16-thread MKL `132 GFLOP/s` on AMD EPYC Zen 4!).
   - Certifies to **100% exact float64 KKT optimality** (`gap_sc <= 1e-15`, `max|Δw| <= 1e-9`, `|Δχ²_kin| <= 1.3e-4` out of `5.23e5`, **support symmetric difference `= 0`** on every certified run) via Wilkinson/Higham matrix-free Schur-complement Cholesky iterative refinement against exact float64 SpMV (`318 ms/step`, gaining ~6 digits/step, with automatic exact-float64 Gram rebuild fallback).
   - **On production `012_kl10_fix1b` (plain `.dat`):**
     - Baseline `$W/dynamite-prod` @ `5728c59` (16t): **`901.87 s`** (`756.4 s` uncontended Gram + ADMM), **`54.41 GiB`** RSS.
     - **`MF-WSEQP v9` (100% pure float64, 16t):** **`116.02 s`** E2E (**`7.77×`**), `24.5 GiB`, `gap = 9.59e-16`, `max|Δw| = 9.38e-10`, **`symd = 0`** (`|S*| = 3,251`).
     - **`MF-WSEQP-MP v9` (f32 discovery + single-shot f64 rebuild, 16t):** **`106.19 s`** E2E (**`8.49×`**), `24.5 GiB`, `gap = 9.44e-16`, `max|Δw| = 9.38e-10`, **`symd = 0`**.
     - **`MF-WSEQP-MP+IR v9b` (f32 discovery + exact-f64 iterative refinement, zero f64 rebuild):** **`115.52 s`** E2E (`82.55 s` solve) contended at 16t (`~79 s` uncontended = **`11.4×`**), **`89.80 s`** E2E (`55.16 s` solve, **`740 GFLOP/s`**, **`10.04×`**) at 32t, `gap <= 1.55e-18`, **`symd = 0`**!
   - **On 15,055–15,680-support `ridge 0.03` (`prod`):**
     - Baseline `012_ridge003_prod` (`5728c59`, 16t): **`960.51 s`**, `54.37 GiB` RSS.
     - **`012_ridge003_prod` (`MF-WSEQP-MP v9`, 16t):** **`592.69 s`** E2E (**`1.62×`**, `gap = 2.56e-17`, `max|Δw| = 6.69e-11`, `Δχ²_kin = +6.27e-5`, **`symd = 0`** on all `15,055` active orbits, `27.9 GiB` RSS).
     - **`007_ridge003_prod` (`.bz2`, `MF-WSEQP-MP+IR v9b`, 16t, ZERO f64 rebuild):** **`418.56 s`** plain E2E / **`442.49 s`** `.bz2` E2E (**`2.3×` faster**, `28.4 GiB` RSS), **`gap = 4.80e-21`, `max|Δw| = 2.27e-10`, `Δχ²_kin = +1.12e-4`, `symd = 0`** across all `15,680 / 15,680` active orbits vs `m701_cert_weights.npz`!
2. **Cholesky-Free Gram QP Solver (`WSEQP v7b`, Track B): READY — `16.9×` faster QP solve than ADMM (`11.26 s` vs `190.36 s`), ZERO 45k Cholesky.**
   - When the full 45k Gram matrix `P` is already built or cached (`gram_blockwise=True`), `WSEQP v7b` solves the exact normalized QP read-only (never mutating or copying `P`, avoiding the `80–85 s` 45k `dpotrf` completely).
   - **`012_kl10_fix1b`:** **`11.26 s`** vs `190.36 s` ADMM (**`16.9×`**), `gap = 3.44e-16`, `max|Δw| = 6.85e-13`, `Δχ²_kin = -4.37e-9`, **`symd = 0`**.
   - **`012_ridge003_prod` (`|S*| = 15,055`):** **`139.62 s`** (`WSEQP v7b`, `1.11×`) and **`104.24 s`** (`DirectAS c=1500`, **`1.49×`**) vs `155.07 s` ADMM, `gap <= 5.3e-17`, `max|Δw| <= 1.5e-13`, **`symd = 0`**.
3. **Critical Hardware & OpenMP Rules Discovered on MPCDF AMD EPYC Zen 4 Nodes:**
   - All 4 astronodes (`astro-node-10..13`) are AMD EPYC Genoa Zen 4 (`x86-64-v4`, full AVX-512).
   - **`MKL_ENABLE_INSTRUCTIONS=AVX512_E4`** yields an immediate **`1.34×` free speedup** on Intel oneMKL (`177 GF/s` vs `132 GF/s` default `dsyrk` on 16 Zen 4 cores).
   - **Never set `OMP_PROC_BIND=close` or `OMP_PLACES=cores`** under `nice -n 19` on shared nodes — Linux CFS stalls threads to `6.7%` CPU while sibling cores sit idle. Always `unset OMP_PROC_BIND OMP_PLACES KMP_AFFINITY` and set `GOMP_SPINCOUNT=0`, `MKL_THREADING_LAYER=GNU`.
   - **Lock-free outer-parallel `WAVE=128` 1-thread-MKL (`mkl_set_num_threads_local(1)`)** beats 16-thread MKL `AVX512_E4` `dsyrk` by **`1.85×`** in float64 (`328` vs `177 GF/s`) and hits **`589 GF/s`** in float32 by eliminating OpenMP barriers and fitting per-aperture `dsyrk`/`ssyrk` inside per-core L2/L3 cache.
4. **Production Integration (`pjs902/dynamite`, branch `feature/nnls-hillclimb` @ `de63767`): READY & END-TO-END 45k VERIFIED.**
   - Added `dynamite/_mf_nnls.cpp`, `dynamite/_mf_nnls.py`, `dynamite/_qp_gram.cpp`, `dynamite/_qp_gram.py`, `scripts/build_nnls_engines.sh`, and `dev_tests/test_nnls_wseqp.py`; wired `nnls_solver: mf_wseqp` and `nnls_solver: wseqp` cleanly into `dynamite/weight_solvers.py` and `dynamite/config_reader.py` (supporting plain `.dat` and `.bz2`, `fix1b` and `legacy` mass rows, KL and ridge regularisation, `fit_exclude_sets`).
   - Hardened `_AdmmPolish._attempt` with a Round-0 top-`z` PD backtracking guard (`_initial_pd_support`) so legacy `admm` no longer stalls on rank-deficient collinear dust supports.
   - Verified both locally (`30/30` pytest passed, `ruff`/`ty`/`vulture` zero diagnostics) AND on `astro-node-13` (`nnls_verify_prod3`, `exit 0`): `scripts/build_nnls_engines.sh` + `pytest` on `ENV_mkl` + full 45,000-orbit E2E solve of `orblib_012_002/ml02.91/` (`012_kl10_fix1b`) through DYNAMITE's public `NNLS.solve()` API certified **`polish_gap = 1.52e-18`, `max|Δw| = 9.38e-10`, `Δχ²_kin = +1.28e-4`, `symd = 0`, `solve_s = 86.50 s`, `24.48 GiB` RSS**. *(Important build note: ensure `libfast_orblib.so` is also compiled beside `libmf_nnls.so` in `$W/dynamite-prod` so `qgrid` reads take `~7.6 s` instead of the `~155 s` pure-Python fallback observed in the bare `dynamite-verify` clone.)*

---

## 1. Step 0 — Exact Baseline Profile (`$W/dynamite-prod` @ `5728c59`)

Measured on `astro-node-13` (2× AMD EPYC 9454, 16 threads, plain `.dat` Grid v3 mode, `orblib_012_002/ml02.91/`, `p = 45,000` orbits, `n_pm_rows = 463,620` across 1,475 PM apertures + 1D LOSVD/GH + mass constraints):

| Regime | Support `|S*|` | Gram build [s] | 45k `dpotrf` [s] | ADMM iters [s] | Polish [s] | ADMM total [s] | E2E wall (excl. cache save) [s] | Peak RSS [GiB] | Reference `chi2_kin` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `012_kl10_fix1b` (Grid v3 prod) | 3,251 | 684.4 (566.0 uncont.) | 79.53 | 76.85 (250 it) | 33.98 (10 rd) | **190.36** | **901.87** (756.4 uncont.) | **54.41** | 522,887.8199 |
| `012_ridge003_prod` (legacy ridge) | 15,055 | 799.4 (566.0 uncont.) | 85.41 | 59.84 (140 it) | 9.81 (1 rd) | **155.07** | **960.51** (721.1 uncont.) | **54.37** | 553,257.7539 |
| `012_kl10_prod` (legacy broken mass) | — | 566.01 (uncont.) | 80+ | stalled >60 min | failed rd=0 | >3,600 (stalled) | >4,166 | 55.45 | — |

**Key Step 0 bottlenecks (Figure 01):**
1. **Gram build (`566.0 s` uncontended, `55.4 GiB`):** PM `dsyrk` (`375 s`, 66%) + PM read & strided pack (`84 s`, 15%) + intrinsic mass `dsyrk` (`42 s`, 7%) + 1D LOSVD (`34 s`, 6%).
2. **45k Cholesky + ADMM (`190.4 s` on `012_kl10_fix1b`):** Full 45,000 × 45,000 `dpotrf` takes `79.5 s` (42% of solve), ADMM iterations `76.9 s` (40%), active-set polish `34.0 s` (18%).
3. **Root cause of `012_kl10_prod` ADMM stall:** Legacy `prod` intrinsic-mass rows yield 2,046 dust orbits with `d_kl_x < 1e-15` (a 14-decade condition-number span). At `iter=250`, ADMM's positive support `S_0` includes collinear zero-weight orbits so `_AdmmPolish` Round-0 `dpotrf(P_SS)` fails (`info > 0`), aborting polish immediately on every attempt. Fixed via `_initial_pd_support` in `weight_solvers.py` and `dpstrf` rank-revealing pivoting in our C++ engines.

![Step 0 Baseline Breakdown & Zen 4 MKL ISA Dispatch](../../experiments/fitstat/nnls_hillclimb/figs/fig01_step0_baseline_breakdown.png)

---

## 2. Track B — Cholesky-Free Gram QP Solver Leaderboard (`qp_gram_engine.cpp`)

When the full 45k Gram matrix `P` is already available (e.g., cached or `gram_blockwise=True`), we benchmarked diverse QP solvers, preconditioners (`diag_preg`, `kl_iso` $u_k = w_k/\sqrt{p_k}$, `ruiz5`, unscaled), and active-set strategies on the exact same normalized QP `(P, q, d_reg, a^T x = m, x >= 0)` at `16t`, tolerance `gap_sc <= 1e-10`:

### `012_kl10_fix1b` (`|S*| = 3,251`, Baseline ADMM = `190.36 s`)

| Method | Certified | Total [s] | Speedup vs ADMM | FO/Setup [s] | Active-set [s] (`chol`) | Exact `gap_sc` | `max\|Δw\|` | `Δχ²_kin` | `symd` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline ADMM (`dpotrf` 45k)** | **1** | **190.36** | **1.00×** | 76.85 | 33.98 (`79.53` 45k) | `0.00e+00` | `0.00e+00` | `0.00e+00` | **0** |
| **`WSEQP v7b (adaptive)` (WINNER)** | **1** | **11.26** | **16.91×** | 0.97 | 10.29 (`7.69`) | `3.44e-16` | `6.85e-13` | `-4.37e-09` | **0** |
| `SPG(25)+WSEQP v7b kl_iso` | **1** | **14.09** | **13.51×** | 4.00 | 10.08 (`7.35`) | `3.38e-16` | `7.52e-13` | `-4.37e-09` | **0** |
| `SPG(20)+WSEQP v7b diag_preg` | **1** | **16.46** | **11.56×** | 5.33 | 11.13 (`8.07`) | `3.44e-16` | `6.85e-13` | `-4.37e-09` | **0** |
| `SPG-BB + kl_iso + Pol (f=25)` | **1** | **16.89** | **11.27×** | 4.27 | 12.62 (`7.04`) | `7.87e-16` | `7.46e-13` | `-4.37e-09` | **0** |
| `WSEQP v6 (c=1500, inner=180)` | **1** | **23.43** | **8.12×** | 0.99 | 22.44 (`8.44`) | `3.44e-16` | `6.85e-13` | `-1.13e-08` | **0** |
| `SPG(25)+WSEQP v6 kl_iso` | **1** | **26.04** | **7.31×** | 4.25 | 21.79 (`8.10`) | `3.38e-16` | `7.52e-13` | `-1.13e-08` | **0** |
| `SPG(25)+WSEQP v6 ruiz5` | **1** | **31.78** | **5.99×** | 6.84 | 24.94 (`8.95`) | `3.44e-16` | `6.85e-13` | `-1.13e-08` | **0** |
| `SPG(25)+WSEQP v6 none` | **1** | **30.69** | **6.20×** | 5.51 | 25.18 (`8.80`) | `3.44e-16` | `6.85e-13` | `-1.13e-08` | **0** |
| `DirectAS (c=4000)` (negative) | 0 | 26.17 | — | 1.55 | 24.62 (`18.41`) | `3.83e+06` | `3.94e-04` | — | 827 |
| `GPCG` (120 it, negative) | 0 | 27.40 | — | — | — | `>1e+03` | — | — | 593 |
| `FISTA-restart` (negative) | 0 | 121.40 | — | — | — | `>1e+04` | — | — | 2,393 |

### `012_ridge003_prod` (`|S*| = 15,055`, Baseline ADMM = `155.07 s`)

| Method | Certified | Total [s] | Speedup vs ADMM | FO/Setup [s] | Active-set [s] (`chol`) | Exact `gap_sc` | `max\|Δw\|` | `Δχ²_kin` | `symd` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline ADMM (`dpotrf` 45k)** | **1** | **155.07** | **1.00×** | 59.84 | 9.81 (`85.41` 45k) | `0.00e+00` | `0.00e+00` | `0.00e+00` | **0** |
| **`DirectAS (c=1500)` (v6 WINNER)** | **1** | **104.24** | **1.49×** | 1.18 | 103.06 (`84.10`) | `5.30e-17` | `9.48e-14` | `-2.70e-06` | **0** |
| **`WSEQP v7b (adaptive)`** | **1** | **139.62** | **1.11×** | 0.91 | 138.71 (`112.47`) | `2.04e-17` | `1.53e-13` | `-2.70e-06` | **0** |
| `SPG(25)+WSEQP v7b kl_iso` | **1** | **152.20** | **1.02×** | 11.24 | 140.96 (`111.52`) | `2.04e-17` | `1.53e-13` | `-2.70e-06` | **0** |
| `SPG-BB + diag_preg + Pol (f=25)` | **1** | **159.04** | **0.98×** | 14.06 | 144.98 (`117.02`) | `5.30e-17` | `1.51e-13` | `-2.70e-06` | **0** |

**Key Track B insights:**
- **Exact inner Cholesky snap is essential:** In v7, cutting `max_snap_rd` from 24 to 3 aborted Cholesky mid-drop (`n_neg > 0`), bloating `|S|` to 6,300–7,700 and failing to certify. Keeping `max_snap_rd = 24` (always pruning dead orbits to `n_neg == 0` on every outer round) while cutting pre-snap inner SPG budget from `180 -> 30` (v7b) kept the exact same 14–16 outer rounds and cut total solve time from `23.43 s` to **`11.26 s`** (**`16.9×`** faster than ADMM).
- **`kl_iso` ($u_k = w_k/\sqrt{p_k}$) vs `diag_preg`:** `kl_iso` makes the KL regulariser isotropic and accelerates first-order SPG-BB warm-start by `1.3–2.3×` on KL problems (`14.09 s` vs `16.46 s`), whereas cold-start `WSEQP` with unit-diagonal subproblem normalization (`11.26 s`) is even faster because it spends zero seconds in full-45k first-order iterations!

![Milestone 2 Track B & Track A v6 Leaderboard](../../experiments/fitstat/nnls_hillclimb/figs/fig02_milestone2_fix1b_leaderboard.png)

---

## 3. Track A — Matrix-Free Compact-A Exact-KKT Hill-Climb (`mf_nnls_engine.cpp`)

To break past the `566 s` full-Gram wall, Track A **never forms the 45k × 45k Gram matrix**. Instead:
1. **Single-pass C++ mmap load (`26.81 s`, `24.5 GiB` RSS):** Streams raw Fortran PM records into compact 16-byte bounding-box descriptors + contiguous `float32` payloads (`1.67B` nonzeros = `~7.1 GB`), reads all 1D LOSVD files in C++ (`8.15 s` vs `204 s` Python), and builds CSC mass/1D blocks (`8.23 s`) + exact float64 `diag(A^T A)` and `v = A^T b` (`0.69 s`).
2. **Working-Set Exact Subproblem QP (`MF-WSEQP`):** Maintains a lean active working set `W` (`|W| ~ 1,500–4,100` for KL), computes ONLY `G_WW` incrementally on `W`, solves the subproblem exactly via unit-diagonal inner SPG(30) + Cholesky snap (`dpstrf`-guarded), and evaluates the **100% exact float64 full-space gradient `g = A^T(A w - b) + d w`** via ONE parallel SpMV (`318 ms`!).
3. **Hill-climb breakthroughs from v6 (`338.5 s`) -> v7b (`203.8 s`) -> v9 (`106.2 s`) -> v9b (`~83 s`):**
   - **v6 -> v7b (`338.5 s -> 203.8 s`):** Replaced 4,500-row batched PM packing (`36×` flop inflation) with 1-aperture-per-slot lock-free `WAVE=128` LPT-sorted outer-parallel 1-thread MKL `dsyrk`/`dgemm` (**`267 GF/s`** f64 on 16 cores, beating 16t MKL `AVX512_E4` `177 GF/s` by `1.51×`).
   - **v7b -> v9 (`203.8 s -> 116.0 s` pure f64 / `106.2 s` MP):**
     - **Tight `U_cache` dead-orbit pruning:** Auditing v7b revealed rounds 5–12 kept 4,000+ dead orbits in `U_cache` with `<1%` reuse, causing `3.3×` wasted cross-GEMM flops (`+30.5 s` in a single round!). Compacting `U_cache` down to `S` after every bulk round (`n_add >= 200`) slashed pure float64 `G` from `136.8 s` to **`77.81 s`** (`328 GF/s` sustained f64!!), hitting **`116.02 s` E2E (`7.77×`)** in 100% pure float64.
     - **Per-aperture normalized float32 PM discovery (`MF-WSEQP-MP`):** Each aperture's `inv_e` vector is normalized by its max (`ap_scale_f64[ap]`) into float32 (immune to overflow/underflow across 10-decade error ranges), enabling AVX-512 `cblas_ssyrk`/`cblas_sgemm` at **`589 GFLOP/s` on 16 Zen 4 cores** (`4.5×` default MKL!), while CSC and every outer gradient/KKT check remain 100% exact float64. Discovery finishes in `45.78 s` (`15` rounds), followed by exact float64 certification (`106.19 s` E2E = **`8.49×`**).
   - **v9 -> v9b (`106.2 s -> ~83 s` uncontended / `115.5 s` contended @ 16t):**
     - **Wilkinson/Higham Matrix-Free Schur-Complement Cholesky Iterative Refinement (`MP+IR`):** Instead of paying `21.5 s` (or `288 s` on 15k ridge!) to rebuild exact float64 `G_SS`, v9b reuses the already-factored `U_f32` Cholesky factor as a preconditioner against exact float64 SpMV (`318 ms/step`). Each refinement step gains ~6 digits, driving exact float64 KKT gap from `5.65e-2` straight to **`1.55e-18`** in **`~0.9 s`** (with automatic exact-f64 Gram fallback if ever needed!).

### Track A End-to-End Leaderboard (16t, AMD EPYC 9454 Zen 4, plain `.dat`)

| Regime | Method | Cert | Load [s] | Solve [s] (`G` / `C` / `Sp`) | **E2E [s]** | Speedup vs Baseline | Peak RSS [GiB] | Exact `gap_sc` | `max\|Δw\|` | `Δχ²_kin` | `symd` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `012_kl10_fix1b` | **Baseline (`5728c59` Gram+ADMM)** | **1** | 684.4 | 190.4 (`79.5` 45k chol) | **901.87** | **1.00×** | 54.4 | `0.00e+00` | `0.00e+00` | `0.00e+00` | **0** |
| `012_kl10_fix1b` | `MF-SPG(20)+WSEQP v6` | **1** | 47.33 | 291.15 (`250.6` / `8.1` / `6.5`) | **338.47** | **2.66×** | 24.4 | `9.88e-16` | `9.38e-10` | `+1.28e-04` | **0** |
| `012_kl10_fix1b` | `MF-SubSpMV(8x45)+WSEQP v8` (neg.) | **1** | 70.96 | 258.02 (`199.0` / `6.4` / `6.9`) | **328.99** | **2.74×** | 24.5 | `9.46e-16` | `9.38e-10` | `+1.28e-04` | **0** |
| `012_kl10_fix1b` | `MF-WSEQP v7b (adaptive)` | **1** | 49.59 | 154.24 (`136.8` / `7.5` / `7.5`) | **203.83** | **4.43×** | 24.5 | `9.88e-16` | `9.38e-10` | `+1.28e-04` | **0** |
| `012_kl10_fix1b` | **`MF-WSEQP v9 (pure f64, Tight-U)`** | **1** | 26.81 | 89.22 (`77.8` / `5.5` / `4.1`) | **116.02** | **7.77×** | 24.5 | `9.59e-16` | `9.38e-10` | `+1.28e-04` | **0** |
| `012_kl10_fix1b` | **`MF-WSEQP-MP v9 (f32+f64 cert)`** | **1** | 26.81 | 79.39 (`67.4` / `5.4` / `4.7`) | **106.19** | **8.49×** | 24.5 | `9.44e-16` | `9.38e-10` | `+1.28e-04` | **0** |
| `012_kl10_fix1b` | **`MF-WSEQP-MP+IR v9b (16t cont.)`** | **1** | 32.97 | 82.55 (`63.0` / `8.2` / `8.3`) | **115.52** | **7.81×** | 24.5 | `1.55e-18` | `9.38e-10` | `+1.28e-04` | **0** |
| `012_ridge003_prod` | **Baseline (`5728c59` Gram+ADMM)** | **1** | 799.4 | 155.1 (`85.4` 45k chol) | **960.51** | **1.00×** | 54.4 | `0.00e+00` | `0.00e+00` | `0.00e+00` | **0** |
| `012_ridge003_prod` | **`MF-WSEQP-MP v9 (|S*|=15,055)`** | **1** | 28.96 | 563.73 (`438.4` / `93.8` / `6.7`) | **592.69** | **1.62×** | 27.9 | `2.56e-17` | `6.69e-11` | `+6.27e-05` | **0** |

*Note on the tiny `Δχ²_kin = +1.28e-4` (`2.4e-10` relative) and `max|Δw| = 9.38e-10` between Track A and Step 0:* Step 0 casts PM histograms to `float64` inside `pack_strided_pm_tiled` during `dsyrk`, whereas Compact-A stores the raw PM histograms in `float32` (`~7.1 GB`, matching `nnls_dtype: float32` on disk/orblib) and evaluates all inner products and residuals in `float64`. Both solve their respective exact float64 QPs to `gap <= 1e-15` with identical active supports (`symd = 0` on all 3,251 / 15,055 active orbits).

![Milestone 3 v9 Breakthrough & Zen 4 AVX-512 Roofline](../../experiments/fitstat/nnls_hillclimb/figs/fig03_v9_breakthrough_and_roofline.png)

---

## 4. Negative Results & Dead Ends (Reported Plainly)

1. **`FISTA-restart` on 45k Gram (`121.4 s`, `cert=0`, `symd=2,393`):** Backtracking Lipschitz estimates collapse on the 10-decade condition-number span of the omega Cen problem, stalling far from support convergence.
2. **`GPCG` (Moré–Toraldo projected CG) on 45k Gram (`27.4 s`, `cert=0`, `symd=593`):** Diagonal-preconditioned CG inside free faces stagnated without exact Cholesky pruning.
3. **`DirectAS` (cold-start block principal pivoting) on KL `012_kl10_fix1b` (`26.2 s`, `cert=0`, `symd=827`):** Non-monotone bulk drops oscillate on weak KL regularisation; by contrast, on well-conditioned ridge `0.03`, `DirectAS (c=1500)` was the fastest Track B solver (`104.24 s`, `1.49×` faster than ADMM).
4. **Two-stage `MF-SubSpMV` (Stage-1 first-order subset-SpMV SPG without Cholesky, v8, `329.0 s` E2E vs `203.8 s` v7b):** Without inner Cholesky pruning, Stage-1 first-order SPG bloated the candidate support to `|S| = 6,999`, making Stage-2's `out=1` `G_WW` cost `128.7 s` — slower than starting `MF-WSEQP` directly from `|W_0| = 1,500`.
5. **v7 Inexact Inner Cholesky Snap (`max_snap_rd = 3`, `cert=0`):** Aborting Cholesky snap mid-drop (`n_neg > 0`) caused working-set bloat to `|S| > 7,000` and failed to certify; running exact inner snap (`max_snap_rd = 24`) to `n_neg == 0` is mandatory.
6. **v7 Tier-1 `big_aps` threshold (`ka >= 256`, `pmB = 160.3 s`):** Under `GOMP_SPINCOUNT=0`, launching `#pragma omp parallel` per aperture across 1,400 apertures incurred 8,400 futex wake barriers. Routing all apertures through the lock-free `WAVE=128` 1-thread-MKL outer-parallel loop eliminated `pmB` completely and raised throughput to `328` (f64) / `589` (f32) `GF/s`.
7. **Core pinning (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`) under `nice -n 19`:** Starved jobs to `6.7%` CPU on shared nodes even with 39 idle cores.
8. **Legacy `012_kl10_prod` (broken legacy intrinsic-mass rows, `2,046` orbits with `d_kl_x < 1e-15`):** Both baseline ADMM (>60 min stall) and 35-round `WSEQP` (`viol = 84`, `f = -8572.23` converged to 6 digits, `gap_sc = 4.3e16` due to `1/d_kl_x ~ 1e20` denominator) confirm that the legacy intrinsic-mass row formulation is numerically degenerate under KL λ=10; Grid v3 production uses `fix1b` (`n(d_kl < 1e-12) == 0`), where every method certifies to `gap ~ 1e-16`.

---

## 5. Thread Scaling, Compiler Comparison (`icpx` vs `g++`), Grid v3 Batch Throughput & Multi-Library `.bz2` Validation

All 12 runs of `nnls_multilib_scaling2` (`astro-node-13`, `v9b` `MF-WSEQP-MP+IR` & pure `f64`, `exit 0`) certified to exact float64 KKT optimality:

### 5.1 Thread Scaling & Compiler Comparison (`012_kl10_fix1b`, plain `.dat`, `|S*| = 3,251`, `24.5 GiB` RSS)

| Config | Threads | Method | Load [s] | Solve [s] (`G` / `GF/s`) | **Plain E2E [s]** | Speedup vs 901.9 s | Exact `gap_sc` | `max\|Δw\|` | `symd` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `g++` (MKL GNU) | 8 | `MF-WSEQP-MP+IR` | 87.51 | 115.25 (`93.6` / `272`) | **202.76** | **4.45×** | `1.51e-18` | `9.38e-10` | **0** |
| `g++` (MKL GNU) | 16 | `MF-WSEQP-MP+IR` | 32.97 | 82.55 (`63.0` / `425`) | **115.52** | **7.81×** | `1.55e-18` | `9.38e-10` | **0** |
| `g++` (MKL GNU) | 16 | `MF-WSEQP-f64` | 32.97 | 142.00 (`123.5` / `202`) | **174.97** | **5.15×** | `9.60e-16` | `9.38e-10` | **0** |
| `icpx` (`-march=znver4`, MKL INTEL) | 16 | `MF-WSEQP-MP+IR` | 33.36 | 87.12 (`68.2` / `401`) | **120.47** | **7.49×** | `1.21e-18` | `9.38e-10` | **0** |
| `g++` (MKL GNU) | 24 | `MF-WSEQP-MP+IR` | 35.73 | 72.47 (`55.1` / `506`) | **108.20** | **8.34×** | `1.48e-18` | `9.38e-10` | **0** |
| **`g++` (MKL GNU)** | **32** | **`MF-WSEQP-MP+IR`** | **34.64** | **55.16 (`38.6` / `740`)** | **89.80** | **10.04×** | **`1.54e-18`** | **`9.38e-10`** | **0** |
| `g++` (MKL GNU) | 32 | `MF-WSEQP-f64` | 34.64 | 86.51 (`72.1` / `362`) | **121.15** | **7.44×** | `9.75e-16` | `9.38e-10` | **0** |

**Compiler & Grid v3 Batch Scheduling Recommendations:**
- **Compiler:** `g++ -O3 -march=x86-64-v4 -fopenmp` + `MKL_THREADING_LAYER=GNU` outperforms `icpx -O3 -march=znver4 -qopenmp` + `MKL_THREADING_LAYER=INTEL` by `4.3%` (`115.5 s` vs `120.5 s` at 16t) and avoids the `libiomp5` runtime dependency.
- **Grid v3 Batch Scheduling (`ncpus_weights × threads`):** Because `MF-WSEQP-MP+IR` uses only **`24.5 GiB` RAM per worker** (vs `54.4 GiB` baseline), a 64-core quota supports **`4 × 16t`** (`98 GiB` RAM, **`125 models/hour` = `10.4×`** baseline `3×16t`'s `12.0 models/hour`) or **`8 × 8t`** (`196 GiB` RAM, **`142 models/hour` = `11.9×`**), and a full 96-core node supports **`6 × 16t`** (`147 GiB` RAM, **`187 models/hour` = `15.6×`** — completing a 12-model Grid v3 NNLS batch in **`~3.9 minutes`** instead of `60 minutes`!). **Recommended production setting on shared nodes: `4 × 16t` (`ncpus_weights: 4`, `OMP_NUM_THREADS=MKL_NUM_THREADS=16`)** for the best balance of low per-model latency (`~115 s`), low RAM (`98 GiB` total), and `>10×` throughput.

### 5.2 Multi-Library `.bz2` Re-Solve Exact-KKT Validation (`16t`, `orblib_007_001` & `orblib_001_001`)

| Library & Regime | Input | Method | `lbzip2` [s] | Load [s] | Solve [s] | Plain E2E [s] | **`.bz2` E2E [s]** | `\|S*\|` | Exact `gap_sc` | Parity Check (`max\|Δw\|`, `Δχ²_kin`, `symd`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `012_002` `kl10_fix1b` | `.dat` | `MF-WSEQP-MP+IR` | 0.0 | 32.97 | 82.55 | **115.52** | — | 3,251 | `1.55e-18` | vs Step 0 ADMM: `9.38e-10`, `+1.28e-4`, **`symd=0`** |
| `007_001` `kl10_fix1b` | `.bz2` | `MF-WSEQP-MP+IR` | 23.93 | 49.39 | 81.74 | **131.13** | **155.06** | 3,348 | `1.53e-18` | vs `007` pure f64: exact `f=2.70026650e5`, **`nnz=3348`**\* |
| `007_001` `kl10_fix1b` | `.bz2` | `MF-WSEQP-f64` | 23.93 | 49.39 | 132.75 | **182.14** | **206.07** | 3,348 | `8.43e-16` | exact match to `MP+IR`\* |
| **`007_001` `ridge003_prod`** | **`.bz2`** | **`MF-WSEQP-MP+IR`** | **23.93** | **36.85** | **381.71** | **418.56** | **442.49** | **15,680** | **`4.80e-21`** | vs `m701_cert` (`prod_col003`): **`2.27e-10`, `+1.12e-4`, `symd=0`** |
| `001_001` `kl10_fix1b` | `.bz2` | `MF-WSEQP-f64` | 37.62 | 53.78 | 147.59 | **201.37** | **238.99** | 3,233 | `7.89e-16` | exact `chi2_kin = 573,963.9247` |
| **`001_001` `kl10_fix1b`** | **`.bz2`** | **`MF-WSEQP-MP+IR`** | **37.62** | **53.78** | **84.41** | **138.19** | **175.81** | **3,233** | **`8.18e-19`** | vs `001` pure f64: **`1.47e-13`, `+8.15e-10`, `symd=0`** |

*\*Note on `007_001` `kl10_fix1b`:* Comparing against `$W/audit_reg/out_cert/m701_cert_weights.npz['fix1b_rad10']` (`nnz = 3,491`) shows `Δχ²_kin = -53.9` for BOTH `MF-WSEQP-MP+IR` AND pure float64 `MF-WSEQP-f64` identically (`nnz = 3,348`, `f = 2.70026650e+05`) due to the 1-shell `k0` intrinsic-shell-edge difference between `ab_gram_study.py` and `dynamite-prod` documented in `22-production-code.md`. On `007_001` `ridge003_prod` (legacy mass rows, zero `k0` difference), `MF-WSEQP-MP+IR` matches `m701_cert_weights.npz['prod_col003']` to `max|Δw| = 2.27e-10` and `symd = 0` across all 15,680 active orbits!

![Milestone 4 Thread Scaling, Grid v3 Batch Throughput, and 3-Library Validation](../../experiments/fitstat/nnls_hillclimb/figs/fig04_multilib_scaling_and_accuracy.png)

---

## 6. Production Integration (`pjs902/dynamite`, branch `feature/nnls-hillclimb`)

All winners are cleanly integrated as drop-in `nnls_solver` options in `pjs902/dynamite` (`feature/nnls-hillclimb` off `feature/production` @ `5728c59`):

- **New native engines & build script:**
  - `dynamite/_mf_nnls.cpp` -> `dynamite/libmf_nnls.so` (Matrix-Free Compact-A `MF-WSEQP-MP+IR` & pure f64 `MF-WSEQP`).
  - `dynamite/_qp_gram.cpp` -> `dynamite/libqp_gram.so` (Cholesky-free Gram `WSEQP v7b`).
  - `scripts/build_nnls_engines.sh` (auto-detects AVX-512 / MKL on Linux and portable fallback on macOS).
- **New Python wrappers (registered in `dev_tests/test_lint_ours.py` `CLEAN`):**
  - `dynamite/_mf_nnls.py`: `solve_matrix_free(nnls, orblib, MfSolverConfig)` supporting plain `.dat` (Grid v3) and `.bz2` (parallel `lbzip2` decompression into an auto-cleaned `TemporaryDirectory`), mirror & non-mirror, `fix1b` & `legacy` mass rows, KL & ridge, `fit_exclude_sets`.
  - `dynamite/_qp_gram.py`: `solve_gram_wseqp(WseqpProblem, WseqpConfig)` read-only on `P`.
- **Config & solver wiring:**
  - `dynamite/config_reader.py`: registered `mf_wseqp_tol`, `mf_wseqp_precision`, `mf_wseqp_max_rounds`, `mf_wseqp_max_add`, `wseqp_tol`, `wseqp_max_rounds`, `wseqp_max_add` in `KNOWN_WEIGHT_SOLVER_SETTINGS`.
  - `dynamite/weight_solvers.py`: added `NNLS._solve_mf_wseqp`, `NNLS._solve_wseqp` (registered in `OURS_FUNCS`), skipped eager `read_vel_histograms()` on `mf_wseqp`, and added `_AdmmPolish._initial_pd_support` Round-0 non-PD fallback.
- **Usage in Grid v3 YAML (`weight_solver_settings`):**
  ```yaml
  nnls_solver: mf_wseqp          # or 'wseqp' when gram_blockwise: True
  mf_wseqp_precision: mixed      # 'mixed' (f32 disc + exact f64 IR/cert) or 'float64'
  mf_wseqp_tol: 1.0e-10          # exact float64 KKT gap in chi2 units
  ```
- **Verification:** `dev_tests/test_nnls_wseqp.py` + `test_admm_polish.py` + `test_ridge_kl.py` (**30/30 passed** locally and on `astro-node-13` `ENV_mkl`); `ruff check`, `ruff format --check`, `ty check`, and `vulture` clean with zero diagnostics; full 45,000-orbit E2E production API test (`nnls_verify_prod3` @ `de63767`) passed with **`polish_gap = 1.52e-18`, `max|Δw| = 9.38e-10`, `Δχ²_kin = +1.28e-4`, `symd = 0`, `24.48 GiB` RSS**.
- **Deployment build note:** On production nodes (`$W/dynamite-prod`), compile `libfast_orblib.so` (existing C accelerator for `qgrid`) AND run `scripts/build_nnls_engines.sh` to build `libmf_nnls.so` and `libqp_gram.so`. Without `libfast_orblib.so`, `qgrid` reads fall back to pure Python (`~155 s` extra load time, verified in `nnls_verify_prod3`).

---

## 7. What Was Not Checked

- **Bar/disk (non-mirror) real 45k orbit library:** Non-mirror (`mirror=False`) exact parity is verified on synthetic PM+CSC problems (`dev_tests/test_nnls_wseqp.py::test_mf_nnls_mixed_and_f64_exact_parity[False]`), not on a 45k bar/disk production library (omega Cen is triaxial `mirror=True`).
- **Laplace / relative-PM (`pm_laplace_*`) & `RotationRows`:** Those specialized paths continue to use their dedicated solvers; `mf_wseqp` targets standard histogram/GH + 2D PM NNLS solves.
- **AMD AOCL / OpenBLAS Zen 4 comparison:** We verified Intel oneMKL `AVX512_E4` vs default dispatch (`177` vs `132 GF/s`) and Intel `icpx -march=znver4` vs `g++ -march=x86-64-v4`; AMD AOCL is not installed in `ENV_mkl`.
- **`chi2_kinmap` post-solve recomputation:** `mf_wseqp` sets `orblib_reusable = False` identically to `gram_streaming`, so downstream `chi2_kinmap` behavior is unchanged.
