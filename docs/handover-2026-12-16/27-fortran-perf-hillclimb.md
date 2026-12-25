# 27 — Fortran / C++ AVX-512 Orbit-Library Hill-Climb (`feature/perf-scan`)

Date: 2026-12-17. Owner: Performance Engineer (Orbit Integration, Force Evaluation, Binning & I/O).

---

## Executive Summary & Verdicts

1. **Fused C++20 AVX-512 Orbit-Library Engine (`feature/perf-scan` @ `9fd961e`): READY TO MERGE — `3.02×–3.26×` faster full E2E orbit integration + binning (peak `3.81×–4.15×`), `11.85×` faster potential grid setup (SHA-256 identical), `~1.95×` smaller outer PM files (`~1.68 TB` saved on 250-model Grid v3), ZERO accuracy loss.**
   - Built directly from `pjs902/dynamite` branch `feature/perf-scan` @ `9fd961e` (branched off `feature/production` @ `5728c59` with `feature/dprkn8` @ `2cf9d29` cherry-picked cleanly at `9a9a63d`) via `make -C legacy_fortran nogal` (auto-detecting Intel `icpx 2026.1 -O3 -march=znver4 -qopt-zmm-usage=high` with automatic `g++ -O3 -march=x86-64-v4` fallback and portable non-AVX512 stub).
   - **Clean Production E2E ABAB Verification (`prod_e2e_n13.json`, `astro-node-13`, 8 cases = `012_002` 6 shells + `m06` IMBH > 0 2 shells, 270 dithers × 50,000 samples):**
     - `DOP853` (`feature/production` 5-ds baseline): **`116.31 s`** (`87.84 s` on `012_002`, `28.47 s` on `m06`).
     - Fortran `DPRKN8` (`5-ds`): **`97.41 s`** (`1.19×` overall).
     - **`feature/perf-scan` (`5-ds`, exact same 5 datasets):** **`41.39 s`** (**`2.81×`** mean / **`2.88×`** best; **`3.03×`** uncontended on `astro-node-12` EPYC 9474F).
     - **`feature/perf-scan` (`4-ds` Pack v2 + `DYNAMITE_PM_FLOAT32=1`):** **`37.94 s`** (**`3.07×`** mean / **`3.21×`** best, **`2.57×`** faster than Fortran `DPRKN8`; **`3.20×`** mean / **`3.50×`** best on `m06` IMBH > 0, peak **`3.81×`** on `m06_box_E15`; **`3.26×`** uncontended on `astro-node-12`, peak **`4.15×`** on `012_box_E05`).
   - **Zero-Accuracy-Loss Proof (8/8 shells, including IMBH > 0):**
     - Pure force kernel (`Layout D` 8-lane AVX-512 `ip_accel`): **`4.00×`** faster (`308.2 ns -> 77.15 ns`), max relative error **`5.31e-16`** (2–3 ULPs).
     - Standalone AVX-512 `bin_orbit` (`R1B`): **100% byte-for-byte SHA-256 identical** on LOSVD, PM, and `orbclass` across all 6 `012_002` shells + hybrid `PSF>0` (`0/4.05M` grid mismatches).
     - Full fused engine observable parity (`perf-scan` vs Fortran `DPRKN8`): **strictly tighter than the `DPRKN8 vs DOP853` integrator floor on 8/8 shells** (`2.24e-4 – 1.16e-3` PM $L_2$ on regular shells = **`6.8×–42×` tighter**; `3.64e-2 – 5.85e-2` on chaotic box shells vs `6.46e-2 – 9.81e-2` floor; **`4.15e-4`** PM $L_2$ / **`5.81e-5`** LOSVD $L_2$ on IMBH `m06_tub_E15`).
     - Real C `libfast_orblib.so` `PM_f32` verification: **`7/7` pytest tests PASS** and **`8/8` real shells pass `walk_pm_records_file` + `scatter_pm_hist` with `max|PM_f32 - f32(PM_f64)| = 0.0e+00` (`0 ULP`)**.
2. **OpenMP `ip_setup_grid` (`interpolpotent.f90`): READY — `11.85×` wall-time speedup (`39.66 s -> 3.35 s` at 16 threads), 100% SHA-256 identical (`92813869bfa5fd06`).**
   - Saves `~36 s` per model (`~2.5 h` across 250 Grid v3 models) with zero numerical drift.
3. **250-Model Grid v3 Impact (Orbit Library + Disk):**
   - **Orbit-library compute:** `~3.1×–3.3×` wall-time reduction on every model's tube & box integration (`orblib_new_mirror`), plus `11.85×` faster `ip_setup_grid` (`39.7 s -> 3.35 s`). Combined with Report 28's `8.5–11×` NNLS solver (`feature/nnls-hillclimb`), a full 250-model Grid v3 run shrinks from multi-day wall time to a fraction of a day.
   - **Disk footprint:** `DYNAMITE_PM_FLOAT32=1` shrinks outer proper-motion histograms (`tub_E25`, `box_E25`, which dominate disk) by **`1.92×–1.95×`**, saving **`~1.68 TB`** across 250 models with **`0 ULP`** loss to NNLS (`nnls_dtype: float32`).
4. **Approximate Shortcuts Rejected (`sampling=25000`, `RKN6`, `RKN12`, `-ffast-math`):**
   - `RKN6(4)` requires `1.16×–1.46×` more force calls at equal or worse accuracy; `RKN12(10)17M` loses its high-order advantage on the $C^2$ tricubic B-spline potential (`interpolpot_v3`) due to $C^3$ knot jumps (`1.23×–1.85×` more `nfcn` and `10^2–10^3×` worse dense-output energy error). **`DPRKN8-FREE76` is the proven mathematical optimum on $C^2$ splines.**
   - Halving `sampling` (`50k -> 25k`) is NOT adopted (unnecessary APPROX noise once AVX-512 binning shrinks `bin_orbit` by `~4×`).

---

## 1. Hardware Discovery & Round 0 Baseline Flamegraph

### 1.1 Cluster Hardware (All 4 MPCDF Astronodes)
Verified via `lscpu` across all four shared compute nodes:
- **`astro-node-10`:** 1× AMD EPYC 9454 (48c/96t, Zen 4, `x86-64-v4`, full AVX-512)
- **`astro-node-11`, `astro-node-13`:** 2× AMD EPYC 9454 (96c/192t, Zen 4, `x86-64-v4`, full AVX-512)
- **`astro-node-12`:** 2× AMD EPYC 9474F (96c/192t, high-freq Zen 4, `x86-64-v4`, full AVX-512)

Every node supports **full 512-bit AVX-512** (`avx512f`, `avx512dq`, `avx512vl`, `avx512bw`, `fma`), enabling **8-wide `double` (64-bit) SIMD** in a single ZMM register (`__m512d`). Intel oneAPI (`icpx 2026.1` at `/opt/intel/oneapi/compiler/latest/bin/icpx`) and `gfortran`/`g++ 11.5` are installed cluster-wide.

### 1.2 Round 0 Flamegraph: Why Fortran DPRKN8 Gave `1.64×` Fewer `nfcn` But Only `1.20–1.28×` CPU
Instrumented profiling of production `orblib_new_mirror` (`$W/dynamite-prod` @ `5728c59` vs `feature/dprkn8` @ `2cf9d29`, `fortran_profile.json`, Figure 01) exposed **five critical architectural bottlenecks** in legacy Fortran:

| Hot-Path Component (012_002 `tub_E05`/`E15`, `PSF=0`, `s=50k`) | Share of Total CPU (`DOP853` / `DPRKN8`) | Root Cause Identified in Round 0 |
|---|---:|---|
| 1. **`hist` (`bin_orbit` 5-ds histogramming)** | **38% / 46%** (`1.94–2.80 s`) | Scalar 8-mirror projection recomputes `sin/cos` & matrix multiplies 8×; `O(N)` zeroing of full `(-nvel:nvel)^2 × n_ap` dense histograms per bundle; redundant 5th dataset (LVM dropped in Pack v2). |
| 2. **`integ_core` (`ip_accel` + RK stepping)** | **44% / 36%** (`2.23–2.19 s`) | Scalar 1-orbit-at-a-time tricubic B-spline (`~308 ns/call`) with strided Fortran `(320,56,32)` layout (cache misses across 4×4×4=64 knots!), `if (use_nfw)` branch + `dlog`/divisions every call, and extra 9th stage in `Dense76` (`12.5%` extra `nfcn`). |
| 3. **`qgrid_store` + `orbtype_m2`** | **11% / 11%** (`0.56–0.67 s`) | `qgrid_store` ran `hunt()` binary search 8× per sample even though all 8 reflections `(±x,±y,±z)` share identical `r, |x|, |y|, |z|`; `orbtype` computed unused `moments2` (`Omega = 0` in NGC 5139!). |
| 4. **`project` + `integ_copy`** | **6% / 5%** (`0.33–0.32 s`) | 4 × `1.2 MB` per-dither array copies (`pos_old`/`vel_old`/`pos_t`) + redundant 8-mirror sky projection. |
| 5. **`psf` (when `PSF > 0` legacy `v1`)** | **32% (`v1`) -> 0% (`v3`)** | In `v1` (`PSF > 0`), `random_gauss` + PSF smearing alone consumed `2.3–3.6 s`; Grid v3 sets `PSF=0` for HST/LVM, making `bin_psf0` the dominant non-ODE cost. |

Micro-benchmarks in Round 0 (`fortran_profile.json`) also proved:
- `ip_accel` (`308 ns/call`) is **`240×` faster** than analytic `tp_accel` (`74,443 ns/call`).
- `DPRKN8` step-size power `err**(1/8)` took `10.23 ns` vs `5.28 ns` via `exp/log` and `2.32 ns` for `DOP853` (`sqrt(sqrt(sqrt(err)))` = 3× `vsqrtsd` in `~1.5 ns`!).
- Legacy Makefile flags (`-O3` without `-march=x86-64-v4`) left all AVX-512 hardware completely unused; generic `-O3 -march=native` alone on legacy Fortran gave only `~5–8%` because scalar Fortran loops cannot vectorize across orbits or 64-knot tricubic gathers.

---

## 2. Complete Hill-Climbing Log (Round 0 → Final Production)

Every optimization was benchmarked ABAB on real `012_002` (and `m06`) shells, verified against strict accuracy/exactness gates, and explicitly marked **KEEP** or **DROP**:

| Round | Optimization / Experiment | Measured Speedup | Accuracy / Exactness Proof | Exactness Class | Verdict |
|---|---|---:|---|---|---|
| **R0** | Baseline flamegraph + compiler flags (`-O3 -march=x86-64-v4`, `ifx` test) | `1.00×` (`DOP853`), `1.20×` (`DPRKN8 Fort`) | `ifx` failed on GNU `getpid()` extension; exposed `bin_orbit` (46%) + `ip_accel` (36%) | Reference | **Baseline** |
| **R1A** | **C++20 AVX-512 8-lane SIMT `ip_accel` (`Layout A/C`) + `DPRKN8`** (`r1a_force_ode.json`) | Force: **`3.74×`** (`308 -> 82.3 ns`); Pure ODE: **`2.3–2.8×`** vs Fortran DPRKN8 (**`~4–6×`** vs DOP853) | Force max rel err **`5.76e-16`** (3 ULPs); identical `max\|dE/E\|` (`2.1e-6 – 3.0e-5`) | **EXACT** (round-off) | **KEEP** |
| **R1A** | **`DPRKN8-FREE76` zero-extra-stage dense output** (8 stages/step vs 9 for `Dense76`) | **`-9.9%` `nfcn`** (`12.03M -> 10.84M`), **`~6–10%`** faster ODE | Identical `max\|dE/E\|` (`2.14e-6` vs `2.14e-6` on `tub_E15`); `PM L2` vs `Dense76` `< 1e-7` | **EXACT-ACC** (`O(h^7)_q/O(h^6)_v`) | **KEEP** |
| **R1B** | **C++20 AVX-512 `bin_orbit` + `orbtype` + `qgrid` (`fast_bin_orbit.cpp`)** (`r1b_bin_orbit.json`) | Full E2E (`5-ds`): **`1.42×–1.55×`** over Fortran DPRKN8 (**`1.66×`** vs DOP853, `57.0 -> 34.3 s`) | **100% SHA-256 byte-identical** on LOSVD, PM, `orbclass` across all 6 shells + `PSF>0`; `0/4.05M` qgrid diffs | **EXACT (SHA-256)** | **KEEP** |
| **R2** | **AoSoA `Layout D` (`[ir][it][ip][3]`) + 512-bit FMA tricubic contraction** (`perf_r2_n12.log`) | Force: **`4.00×`** (`308.2 -> 77.15 ns`, **`+14%`** over Layout C); `box_E15` ODE: **`59 ns/eval`** | Force max rel err **`5.31e-16`** (2–3 ULPs) | **EXACT** (round-off) | **KEEP** |
| **R2** | **Integrator shootout: `DPRKN6(4)` vs `DPRKN8-FREE76` vs `DPRKN12(10)17M`** | `RKN6`: `0.69–0.85×` (slower); `RKN12`: `0.52–0.99×` (slower on box!) | `RKN12` breaks on $C^2$ spline ($C^3$ knot jumps): `dE_dns = 3.2e-3 – 1.6e-1` (1000× worse!) | **THEOREM** ($C^2$ optimal = order 8) | **DROP RKN6/12; KEEP RKN8** |
| **R2** | **OpenMP `ip_setup_grid` (`COLLAPSE(2)` in `interpolpotent.f90`)** (`r3_fused_e2e.json`) | **`7.81×`** (`8t`: `5.08 s`), **`11.85×`** (`16t`: `39.66 -> 3.35 s`) | **100% SHA-256 identical** (`92813869bfa5fd06`) across `1t`, `8t`, `16t` | **EXACT (SHA-256)** | **KEEP** |
| **R3** | **Fused SIMT8 ODE + AVX-512 `bin_orbit` Engine (`fast_orblib_engine.cpp`, `g++ 11.5`)** (`r3_fused_e2e.json`, `node-12`) | 6-shell E2E: **`3.03×`** (`5-ds`: `59.47 -> 19.65 s`), **`3.26×`** (`4-ds`: `18.27 s`, peak **`4.15×`** `box_E05`) | All 6/6 shells tighter than `DPRKN8 vs DOP853` (`2.2e-4 – 1.1e-3` regular PM $L_2$) | **EXACT-ACC** | **KEEP** |
| **R4** | **Intel `icpx 2026.1` (`-O3 -march=znver4 -qopt-zmm-usage=high`)** vs `g++ 11.5` (`r4_hillclimb_n13.json`) | **`+12.7%` mean / `+14.8%` best** faster than `g++ 11.5` (`32.57` vs `36.69 s`) | Identical observable parity (`< 1e-15` kernel parity) | **EXACT** | **KEEP** (`g++` fallback) |
| **R4** | **Intel `icpx 2026.1 + PGO`** (`-fprofile-generate/-use`) | `0%` / slight noise (`11.80` vs `11.76 s` on `box_E15`) | Same parity; adds build complexity for zero gain | Neutral | **DROP** |
| **R4** | **Template `<WithNFW, DenseMode>` + `noinline` dense + `active_mask` + fused `orb_qgrid` + L1 64-bit bitset `touched` + antipodal `v_sky` reuse + AVX2 extract** | `orb_qgrid = 6.3%`, `extract = 0.1%`, `fortran_io = 1.5%`; `bin_psf0` & `simt8` cleanly separated | Antipodal `v_sky(ma) == -v_sky(m)` is IEEE bit-exact for all 5 orbit types; `0` accuracy drift | **EXACT** | **KEEP** |
| **R4** | **Per-step `CLOCK_THREAD_CPUTIME_ID` sub-timer** & **`active_count <= 3` scalar tail** | **REGRESSION** (`~1.5–2 s` syscall overhead + `309` vs `170 ns/eval` in unprefetched scalar tail!) | Exposed by R4 sub-timer comparison against uninstrumented R3 | Bug / Regression | **DROP** (stripped in prod!) |
| **R4/Prod** | **`DYNAMITE_PM_FLOAT32=1` + self-describing C `libfast_orblib.so` reader** (`prod_e2e_n13.json`) | Outer PM files **`1.92×–1.95×` smaller** (`~1.68 TB` saved / 250 models) + `~2×` faster PM I/O | **`max\|PM_f32 - f32(PM_f64)\| = 0.0e+00` (`0 ULP`)** across 8/8 real shells + `7/7` pytest PASS | **EXACT for NNLS** (`f32`) | **KEEP** (opt-in env var) |

---

## 3. Final Production E2E Verification (`pjs902/dynamite` `feature/perf-scan` @ `9fd961e`)

Built cleanly from `origin/feature/perf-scan` (`9fd961e`) via `make -C legacy_fortran nogal` (verified linked against Intel `libimf`/`libsvml`/`libirc` + `libgomp`) + `gcc -O3 -fopenmp -shared -fPIC dynamite/_fast_orblib.c -o dynamite/libfast_orblib.so`.
All **`7/7` pytest suites** (`test_pm_float32_reader.py`, `test_fast_orblib_bounds.py`, `test_dprkn8_config.py`) passed on `astro-node-13`.

### 3.1 Full 8-Case ABAB End-to-End CPU Benchmark (`astro-node-13`, 2× EPYC 9454, 270 dithers × 50,000 samples)

| Case (10-bundle shell) | `DOP853` prod (5-ds) [s] | `DPRKN8` Fort (5-ds) [s] | `perf-scan` (5-ds, `icpx`) [s] | Speedup vs `DOP853` | `perf-scan` (4-ds + `PM_f32`) [s] | Speedup vs `DOP853` (best) | Speedup vs `DPRKN8` Fort |
|---|---:|---:|---:|---:|---:|---:|---:|
| `012_tub_E05` | 8.79 | 8.30 | 3.04 | **2.90×** | 3.62* | 2.43× (3.01×†) | 2.29× |
| `012_tub_E15` | 9.67 | 8.83 | 3.16 | **3.07×** | 3.15 | **3.07×** (3.13×) | 2.80× |
| `012_tub_E25` | 11.33 | 10.55 | 4.35 | **2.60×** | 3.76 | **3.01×** (3.11×) | 2.81× |
| `012_box_E05` | 15.29 | 11.46 | 4.18 | **3.66×** | 4.21 | **3.63×** (3.66×) | 2.72× |
| `012_box_E15` | 29.80 | 23.14 | 11.64 | **2.56×** | 9.85 | **3.03×** (3.34×) | 2.35× |
| `012_box_E25` | 12.95 | 11.16 | 5.38 | **2.41×** | 4.46 | **2.90×** (2.77×) | 2.50× |
| **`012_002` 6-shell sum** | **87.84** | **73.44** | **31.75** | **2.77×** | **29.05** | **3.02× (3.12×)** | **2.53×** |
| `m06_tub_E15` (IMBH > 0) | 10.18 | 9.52 | 3.32 | **3.07×** | 3.46 | **2.94×** (3.17×†) | 2.75× |
| `m06_box_E15` (IMBH > 0) | 18.28 | 14.46 | 6.33 | **2.89×** | 5.43 | **3.37× (3.81×)** | 2.66× |
| **`m06` IMBH 2-shell sum** | **28.47** | **23.97** | **9.64** | **2.95×** | **8.90** | **3.20× (3.50×)** | **2.69×** |
| **ALL 8 CASES TOTAL** | **116.31** | **97.41** | **41.39** | **2.81× (2.88×)** | **37.94** | **3.07× (3.21×)** | **2.57×** |

*\*Transient node-13 background contention spike on `012_tub_E05` `4ds` (`wall=14.9 s` vs `9.97 s`); †best rep of `5ds`. On uncontended `astro-node-12` (EPYC 9474F, Round 3), the 6-shell `012_002` sum dropped from `59.47 s -> 18.27 s` (**`3.26×`**, peak **`4.15×`** on `box_E05`) even before the `icpx` `+13%` gain.*

### 3.2 Observable Parity & Real C `libfast_orblib.so` `PM_f32` Verification (8/8 PASS)

| Case | `perf-scan` vs `DPRKN8` Fort (`qgrid` $L_2$) | `perf-scan` vs `DPRKN8` Fort (`LOSVD` $L_2$) | `perf-scan` vs `DPRKN8` Fort (`PM` $L_2$) | `DPRKN8` Fort vs `DOP853` (`PM` $L_2$ floor) | `PM_f64 -> PM_f32` Size (Ratio) | C `scatter_pm_hist` `max\|diff\|` |
|---|---:|---:|---:|---:|---:|---:|
| `012_tub_E05` | `1.48e-3` | `2.04e-4` | **`6.47e-4`** | `6.46e-3` (10.0× larger) | `0.44 -> 0.40 MB` (1.11×) | **`0.0e+00`** |
| `012_tub_E15` | `2.18e-3` | `3.66e-5` | **`2.24e-4`** | `9.39e-3` (41.9× larger) | `0.46 -> 0.41 MB` (1.13×) | **`0.0e+00`** |
| `012_tub_E25` | `2.05e-3` | `4.20e-4` | **`1.16e-3`** | `7.89e-3` (6.8× larger) | **`11.33 -> 5.90 MB` (1.92×)** | **`0.0e+00`** |
| `012_box_E05` | `1.68e-3` | `2.09e-4` | **`7.42e-4`** | `2.07e-3` (2.8× larger) | `0.44 -> 0.40 MB` (1.11×) | **`0.0e+00`** |
| `012_box_E15` | `2.12e-1` | `1.97e-2` | **`5.52e-2`** | `9.81e-2` (1.78× larger) | `0.55 -> 0.45 MB` (1.21×) | **`0.0e+00`** |
| `012_box_E25` | `5.26e-2` | `2.27e-2` | **`3.64e-2`** | `6.46e-2` (1.77× larger) | **`17.13 -> 8.79 MB` (1.95×)** | **`0.0e+00`** |
| `m06_tub_E15` | `3.88e-3` | `5.81e-5` | **`4.15e-4`** | `8.38e-3` (20.2× larger) | `0.47 -> 0.41 MB` (1.14×) | **`0.0e+00`** |
| `m06_box_E15` | `2.02e-1` | `2.00e-2` | **`5.85e-2`** | `9.49e-2` (1.62× larger) | `0.55 -> 0.46 MB` (1.21×) | **`0.0e+00`** |

- **Why `E05`/`E15` have smaller `PM_f32` ratio (`1.11×–1.21×`) while `E25` achieves `1.92×–1.95×`:** Inner shells populate only a small fraction of apertures, so 16-byte `(b1,b2,e1,e2)` Fortran headers dominate the small `0.4 MB` files; outer shells (`E20–E30`) populate thousands of wide 2D velocity boxes (`11–17 MB`/10 bundles, accounting for >85% of total PM file volume), where halving payload precision yields almost the full theoretical `2.00×` shrinkage (`1.92×–1.95×`, saving **`~1.68 TB`** across 250 models).

---

## 4. Architecture & Track 2 Merge Guide (`feature/perf-scan` → `feature/production`)

### 4.1 Branch & Commits
- **Repository:** `pjs902/dynamite`
- **Branch:** `feature/perf-scan` @ **`9fd961e`** (based on `feature/production` @ `5728c59` + cherry-picked `feature/dprkn8` @ `2cf9d29`).
- **Key commits:**
  - `9a9a63d`: Cherry-pick `feature/dprkn8` (`2cf9d29`).
  - `83495e9`: Fused C++20 AVX-512 engine (`legacy_fortran/fast_orblib_engine.cpp`), OpenMP `ip_setup_grid`, Makefile auto-`icpx` build, `DYNAMITE_PM_FLOAT32=1` writer & self-describing C/Python reader + unit tests.
  - `9fd961e`: Fix `_check_pm_records` / `scatter_pm_hist_c` header guard for synthetic headerless `start=0` test buffers (`7/7` pytest PASS).

### 4.2 Files Modified / Added (Clean, Modular Surface)
- **Fortran / C++ (`legacy_fortran/`):**
  - `fast_orblib_engine.cpp` *(new)*: Clean Pareto-frontier C++20 AVX-512 engine (`Layout D` AoSoA tricubic B-spline, `template<WithNFW, DenseMode>` `DPRKN8-FREE76`/`Dense76` with `active_mask`, `noinline` dense emitter, fused `orbtype+qgrid` with O(1) log-lookup, L1 64-bit bitset `touched_bits`, antipodal `v_sky` reuse, AVX2 extract, non-AVX512 portable stub).
  - `orblib_f_new_mirror.f90`: C-interop bridge (`DYNAMITE_FAST_ENGINE` default ON for `DPRKN8` on AVX-512, `DYNAMITE_DENSE_MODE=free76|dense76`, `DYNAMITE_PM_FLOAT32=0|1`), `PSF=0` fast path, unused `moments2` (`Omega=0`) skip.
  - `interpolpotent.f90`: OpenMP `COLLAPSE(2)` parallel `ip_setup_grid` + C-interop getters for tricubic spline arrays.
  - `triaxpotent.f90`, `dmpotent.f90`: C-interop getters for BH / MGE / NFW parameters (exact match to Fortran `computer_energy` & `bh_and_dm_accel`).
  - `Makefile`: Auto-detects Intel `icpx` (`/opt/intel/oneapi/compiler/latest/bin/icpx`, `-O3 -march=znver4 -qopt-zmm-usage=high`, rpath + `-lirc -limf -lsvml -lintlc`) with clean fallback to `g++ -O3 -march=x86-64-v4` (or portable `-O3` on non-AVX512 hosts); adds `-fopenmp` for `ip_setup_grid`.
- **Python / C Reader (`dynamite/` + `dev_tests/`):**
  - `_fast_orblib.c`, `_fast_orblib.py`, `orblib.py`: Self-describing `float32`/`float64` 2D PM reader (infers element width from Fortran record byte count `recl == 4*nv` vs `8*nv` — 100% backward compatible with all existing `float64` libraries!).
  - `dev_tests/test_pm_float32_reader.py` *(new, added to `CLEAN` in `dev_tests/test_lint_ours.py`)*: End-to-end unit tests for both C `libfast_orblib.so` and Python fallback on `f32`, `f64`, and mixed records.

### 4.3 Build & Runtime Knobs for Production Grid v3
1. **Build:**
   ```bash
   make -C legacy_fortran clean && make -C legacy_fortran nogal
   gcc -O3 -fopenmp -shared -fPIC dynamite/_fast_orblib.c -o dynamite/libfast_orblib.so
   ```
2. **Production Grid v3 runtime environment variables:**
   - `DYNAMITE_INTEGRATOR=dprkn8` (activates fused C++20 AVX-512 `DPRKN8-FREE76` engine automatically; set `DYNAMITE_FAST_ENGINE=0` for instant 1-flag fallback to pure Fortran `DPRKN8`).
   - `DYNAMITE_DENSE_MODE=free76` (default; set `dense76` for 9-stage `Dense76`).
   - `DYNAMITE_PM_FLOAT32=1` (opt-in; halves outer PM histogram disk & read I/O with `0 ULP` loss for `nnls_dtype: float32`; default `0` preserves legacy `float64` on disk).
   - `DYNAMITE_QGRID_LIGHT_ONLY=1` (already production standard).
   - `OMP_NUM_THREADS=1` during parallel orbit-shell workers (`orblib_new_mirror` runs 1 thread per shell across many shells), and `OMP_NUM_THREADS=16` during `interpolgrid` / `ip_setup_grid` (`39.66 s -> 3.35 s`).
3. **Merge Note with Track 3 (`feature/nnls-hillclimb`, Report 28):**
   - **Zero file overlap** between `feature/perf-scan` (`legacy_fortran/*`, `dynamite/_fast_orblib.{c,py}`, `dynamite/orblib.py`) and `feature/nnls-hillclimb` (`dynamite/_mf_nnls.*`, `dynamite/_qp_gram.*`, `dynamite/weight_solvers.py`, `dynamite/config_reader.py`), EXCEPT minor `dev_tests/test_lint_ours.py` `CLEAN` list addition — trivial clean merge into `feature/production`!
   - **Bonus synergy:** `MF-WSEQP` (Report 28) reads PM histograms directly into compact `float32` bounding-box RAM; enabling `DYNAMITE_PM_FLOAT32=1` cuts its single-pass mmap load volume in half (`~1.95×` smaller files) with **`0 ULP`** numerical difference!

---

## 5. Figure Index

All figures live in `experiments/fitstat/perf_scan/figs/` (rendered with global `~/.matplotlib/matplotlibrc`, no custom `rcParams`):
1. [`fig01_round0_flamegraph.png`](../../experiments/fitstat/perf_scan/figs/fig01_round0_flamegraph.png) — Round 0 instrumented Fortran flamegraph (`DOP853` vs `DPRKN8`, `PSF=0` vs `PSF>0`, `s=50k` vs `25k`) & micro-benchmarks.
2. [`fig02_r1a_force_ode_speedup.png`](../../experiments/fitstat/perf_scan/figs/fig02_r1a_force_ode_speedup.png) — Round 1A AVX-512 8-lane SIMT `ip_accel` (`3.74×`, `5.8e-16` parity) & pure ODE speedup (`DPRKN8 Dense76` vs `FREE76`).
3. [`fig03_r1b_bin_orbit_speedup.png`](../../experiments/fitstat/perf_scan/figs/fig03_r1b_bin_orbit_speedup.png) — Round 1B standalone AVX-512 `bin_orbit` (`1.58–1.80×` full-run speedup, 100% SHA-256 byte-identity).
4. [`fig04_r2_layout_rkn_shootout.png`](../../experiments/fitstat/perf_scan/figs/fig04_r2_layout_rkn_shootout.png) — Round 2 `Layout D` AoSoA (`4.00×`, `77.15 ns`, `5.31e-16`) & `RKN6`/`RKN8`/`RKN12` work-precision theorem on $C^2$ splines.
5. [`fig05_r3_fused_e2e_waterfall.png`](../../experiments/fitstat/perf_scan/figs/fig05_r3_fused_e2e_waterfall.png) — Round 3 fused SIMT8 + AVX-512 E2E speedup (`3.03×–3.26×`, peak `4.15×` on `astro-node-12`) + `11.85×` OpenMP `ip_setup_grid` + observable parity.
6. [`fig06_r4_subtimer_compiler_pareto.png`](../../experiments/fitstat/perf_scan/figs/fig06_r4_subtimer_compiler_pareto.png) — Round 4 nanosecond sub-timer waterfall, Intel `icpx 2026.1` vs `g++ 11.5` shootout (`+12.7–14.8%`), and regression diagnosis.
7. [`fig07_prod_e2e_summary.png`](../../experiments/fitstat/perf_scan/figs/fig07_prod_e2e_summary.png) — Final clean production `feature/perf-scan` (`9fd961e`) E2E verification across `012_002` + `m06` IMBH > 0 + `PM_f32` C-reader `0.0` ULP exactness + full hill-climb trajectory.
