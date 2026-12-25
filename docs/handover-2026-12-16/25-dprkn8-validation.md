# 25 — DPRKN8 Integrator Validation & Grid v3 Go/No-Go

**Verdict: ADOPT (`orblib_settings.integrator: dprkn8`) for Grid v3.**

The 8th-order FSAL Runge–Kutta–Nyström integrator (`DPRKN8` with our derived `Dense76` continuous output, implemented in `pjs902/dynamite` commit `2cf9d29` / merged onto `feature/production` as `9a9a63d`) passes every correctness, parity, and performance requirement:

- **Default `dop853` stays byte-identical** across all 4 binary output streams (`qgrid`, `losvd`, `pm`, `orbclass`) for both tube and box libraries (verified by SHA-256 against `0de7c1c`), `DPRKN8` is **chunk-invariant** (SHA-256 identical monolithic vs merged chunks), and rotating potentials ($\Omega \neq 0$) log a warning and fall back byte-identically to `DOP853`.
- **Accuracy strictly exceeds `DOP853` at production `accuracy: 1.0d-5`**: 20–200× tighter energy conservation over 200 orbital periods, **0 retries** across all 45,000-orbit production models (vs `14,996` retries on `012_002` and `15,599` retries on `m06` for `DOP853`), and 16–25% lower trajectory noise (`NOISE_RKN / NOISE_DOP = 0.75–0.84`).
- **Statistical acceptance (Tests 2d & 2e) + `1e-7` ground-truth tiebreaker**:
  - On best-fit model `012_002` ($3\text{ seeds}\times 2$, dithering 3, 50,000 samples, 200 periods): $\overline{\Delta\chi^2_{\rm kin}} = -13.3$ (`-0.0024%`, well inside $2\sigma_{\rm DOP}/\sqrt{3} = 40.8$), all 5 datasets match (`hst_pm` `-17.0`, `gaia_pm` `+7.7`, `veldist` `+4.0`, `lvm` `-1.7`, `rvs` `-6.3`), and shell orbit-weight overlap is `0.9961`.
  - On low-$q$, high-IMBH chaotic model `m06` (`orblib_002_002`, $q=0.238$, $M_{\rm BH}=3.56\times 10^4\,M_\odot$): `DPRKN8 @ 1e-5` ($\chi^2_{\rm kin} = 671{,}108 \pm 356$, $\chi^2_{\rm mass} = 100{,}329$) sits $+2{,}587$ above `DOP853 @ 1e-5` ($668{,}520 \pm 539$, $\chi^2_{\rm mass} = 97{,}685$) in central `hst_pm`. A tight-tolerance **`DOP853 @ 1.0d-7` ground-truth tiebreaker** gives $\chi^2_{\rm kin} = 673{,}231.19$, $\chi^2_{\rm mass} = 100{,}033.24$ — proving that `DOP853 @ 1e-5` suffered a `-4,711` (`-2,349` mass) bias from its `~0.3%` secular energy drift and `15,599` retries, whereas `DPRKN8 @ 1e-5` cuts that bias by **2.2×** in $\chi^2_{\rm kin}$, matches $\chi^2_{\rm mass}$ to **0.30%**, cuts seed scatter **1.5×**, and sharpens the `m06 - 012_002` model ranking toward truth.
- **Measured speedup (Test 3)**: **`1.50×` fewer force evaluations** (`107.0B → 71.4B` on `012_002`; `96.7B → 64.3B` on `m06`), **`1.53–2.21×` pure-ODE CPU speedup**, **`1.15–1.19×` ABBAAB 28-core integration wall speedup** (**`1.20–1.24×`** on load-matched pairs), and **`1.15–1.21×` load-matched Fortran CPU speedup** (`~1.7–2.5` core-hours saved per 45k-orbit library). Direct ABBA force-vs-sampling splitting shows that `36–42%` of remaining Fortran orbit-library CPU is in `bin_orbit` (histogramming $50{,}000\times 8$ mirror samples/dither) rather than ODE stepping — directly motivating downstream fused `bin_orbit` work.

![One-page executive summary of DPRKN8 validation](../../experiments/fitstat/dprkn8/figs/fig00_dprkn8_summary.png)

---

## 1. Root-Cause Diagnosis of Prior Prototype & Implementation

The prior `experiments/fitstat/turbo_v4/v4_patches/dprkn_integrators.f90` prototype was marked `BLOCKED` by its own audit due to an unexplained `+6,814` $\chi^2_{\rm mass}$ jump at `dithering=1` and a low-order dense output. Exact rational symbolic verification of all 43 position and 79 velocity special-Nyström (SN) order conditions up to order 8 identified three root causes:

1. **Catastrophic `a62` typo in committed `turbo_v4` Fortran**: `a62 = -54897451/304251000` (an extra trailing zero in the denominator; true Dormand–El-Mikkawy–Prince RKN8(6)8FD value is `-54897451/30425100`). This single typo collapsed the committed prototype from order 8 to **order 2**, causing 10× extra steps and 16% energy drift on IMBH orbits. Fixing `a62` satisfies every 8th-order and embedded 6th-order SN-tree condition to exact rational `0`.
2. **Low-order Hermite dense output**: The prototype used $O(h^6)$ quintic Hermite for $\mathbf{q}$ and **$O(h^4)$ cubic Hermite for $\mathbf{v}$**, producing `5.9%` dense energy spikes on Kepler $e=0.9$ and `4.3%` dense energy spikes on $\omega$ Cen IMBH box orbits at `tol = 1e-5` (degrading the 50,000-sample library to 4th order). We derived **`Dense76`**: a single bootstrapped stage $k_{10} = \mathbf{a}(\mathbf{q}(t_0 + h/3))$ evaluated **only on steps containing output samples**, forming a degree-7 $\mathbf{q}$ / degree-6 $\mathbf{v}$ continuous RKN interpolant with exact endpoint $C^1$ continuity, $\mathbf{v}=\dot{\mathbf{q}}$, Lebesgue constant `1.017`, and exact nonlinear order **$O(h^8)_q / O(h^7)_v$**. Because the embedded error estimator is 6th order ($h \propto \text{tol}^{1/7}$), `Dense76` scales as $\text{tol}^{8/7}$ in $\mathbf{q}$ and $\text{tol}$ in $\mathbf{v}$ and never degrades the 8th-order solution down to `tol = 1e-12`.
3. **Final-step sliver inheritance & safety**: The prototype returned the clamped final step `h = xend - x` as `h_last` to the next dither. Fixed to save and return the unclamped `h_save`, with NaN-safe rejection clamping (`h` shrinks on non-finite `err`).

### Production Integration (`pjs902/dynamite`)
- **Files**: `legacy_fortran/dprkn_integrators.f90` (`dprkn_mod::dprkn8_integrate`), `legacy_fortran/orblib_f_new_mirror.f90`, `legacy_fortran/Makefile`, `dynamite/config_reader.py`, `dynamite/orblib.py`, `dynamite/model_iterator.py`, `dev_tests/test_dprkn8_config.py`.
- **Configuration**: `orblib_settings.integrator` accepts `'dop853'` (default) or `'dprkn8'`, forwarded via `DYNAMITE_INTEGRATOR` in all orbit-library script writers and `_spawn_chunk`. Unknown values raise `ValueError` in Python and `error stop` (exit code 1) in Fortran.
- **Rotating-frame policy ($\Omega \neq 0$)**: Runge–Kutta–Nyström methods require velocity-independent accelerations $\ddot{\mathbf{q}} = \mathbf{a}(\mathbf{q})$, which is violated by the Coriolis term $-2\mathbf{\Omega}\times\mathbf{v}$. When `Omega /= 0.0_dp` and `DYNAMITE_INTEGRATOR=dprkn8`, `orblib_f_new_mirror.f90` prints an explicit warning and falls back to `DOP853`.
- **Retry / dither-inheritance / chunking**: `real_integrator` keeps identical per-orbit reseeding (`ran1`), initial `WORK(7) = RPAR(2)` step reset per orbit bundle, `integrator_dither_rtol` inheritance across dithers, and `0.01` energy-gate retry logic (`RTOL *= 0.1` down to `1e-10`).

### Requirement 1 Verification Proofs (`batch1/parity_summary.json`, commit `2cf9d29`, GCC 11.5 on `astro-node-12`)

| Check | Scope | Result | Evidence |
|---|---|---|---|
| Default `dop853` byte-identity | 20 tube + 20 box bundles on `012_002`, PSF=0, `unset` & `dop853` vs base `0de7c1c` | **PASS** | Identical SHA-256 on all 4 streams (`qgrid`, `losvd`, `pm`, `orbclass`) for both `orblib` (`f725a69a...`) and `orblibbox` (`3da15ec7...`) |
| `DPRKN8` chunk-invariance | Monolithic 20 bundles vs 2×10 chunks merged via `orblib_chunks.merge_files` | **PASS** | Identical SHA-256 on all 3 binary streams (`orblib` qgrid `265c42fd...`, `orblibbox` qgrid `a6c8b66f...`) |
| Rotating bar ($\Omega = 10.0$) fallback | `orblib_bar` with `DYNAMITE_INTEGRATOR=dprkn8` vs `dop853` | **PASS** | `warned=True`, `byte_eq_dop853=True` |
| Unknown integrator guard | `DYNAMITE_INTEGRATOR=bogus_method` | **PASS** | Non-zero exit (`rc=1`) |
| Unit & lint suite | `dev_tests/test_dprkn8_config.py`, `ruff`, `vulture`, `ty` | **PASS** | All config/env/fallback tests pass on rebased `feature/production` (`d570e57`) |

---

## 2. Correctness Validation

### 2a. Analytic Potentials (`fig01_analytic_convergence`)

Tested on 4 exact/semi-analytic potentials (`kepler_e05`, `kepler_e09`, `isochrone`, `harmonic3d`) across fixed step sizes $h$ and tolerances $10^{-3}\text{–}10^{-12}$ (`experiments/fitstat/dprkn8/analytic_tol_sweep.csv`, `analytic_fixed_h.csv`):

| Variant | Fixed-$h$ order ($q_{\rm end} / v_{\rm end} / q_{\rm dense} / v_{\rm dense}$) | Kepler $e=0.5$ (`tol=1e-5`) `nfcn` / max dense $|\Delta E/E_0|$ | Kepler $e=0.9$ (`tol=1e-5`) `nfcn` / max dense $|\Delta E/E_0|$ | Isochrone (`tol=1e-5`) `nfcn` / max dense $|\Delta E/E_0|$ |
|---|---|---|---|---|
| `DOP853` | 8 / 8 / 7 / 7 | `1,935` / `1.95e-4` | `3,891` / `6.28e-4` | `1,132` / `5.32e-5` |
| `DPRKN8_broken` (`a62` typo) | **2.0** / 2.0 / 2.0 / 2.0 | `23,353` / `2.17e-3` | `29,017` / `3.30e-2` | `5,649` / `1.30e-3` |
| `DPRKN8_hermite` (prior) | 8.2 / 8.1 / 5.9 / **4.0** | `1,385` / `1.22e-2` | `2,881` / **`5.89e-2`** | `689` / `1.53e-3` |
| `DPRKN8_free65` (0 extra stage) | 8.2 / 8.1 / 7.7 / 6.1 | `1,385` / `6.35e-5` | `2,881` / `3.79e-4` | `689` / `1.38e-5` |
| **`DPRKN8_dense76` (prod.)** | **8.2 / 8.1 / 8.1 / 7.5** | **`1,538` / `1.39e-5`** | **`3,149` / `8.66e-5`** | **`766` / `3.90e-6`** |

At `tol = 1e-5`, `DPRKN8 Dense76` uses `1.24–1.48×` fewer `nfcn` than `DOP853` while achieving **30–300× smaller trajectory error** and **7–87× smaller dense energy error** (and `1.5–2.5×` fewer `nfcn` at equal accuracy).

![Analytic convergence and work-precision](../../experiments/fitstat/dprkn8/figs/fig01_analytic_convergence.png)

### 2b. Real $\omega$ Cen Potential Trajectories & Conservation (`fig02`, `fig03`)

Six representative orbits from `orblib_012_002` (IMBH + sBH + triaxial MGE $C^2$ tricubic B-spline, `rmin = 3.16e-3"`) were integrated for 200 orbital periods across 7 arms (`dop853_ref` & `dprkn8_ref` at `1e-12`, `dop853_1e5`, `dop853_098`, `dprkn8_broken`, `dprkn8_hermite`, `dprkn8_1e5`; data in `batch1/traj_out/traj_summary.csv`):

| Orbit (shell) | `min_r` [`"`] (`rmin` hits) | `DOP853 1e-5` `nfcn` / max dense $|\Delta E/E_0|$ | `Hermite 1e-5` max dense $|\Delta E/E_0|$ | `Broken a62` max dense $|\Delta E/E_0|$ | **`DPRKN8 Dense76 1e-5`** `nfcn` / max dense $|\Delta E/E_0|$ |
|---|---|---|---|---|---|
| `imbh_box` (E01) | `2.14e-4` (5–6) | `87,351` / **`2.22e-2`** (fails 1% gate) | `4.34e-2` | `1.64e-1` | **`77,089` / `2.72e-4`** (**81× tighter**) |
| `inner_tube` (E02) | `1.39e-3` (2–4) | `95,645` / **`3.01e-2`** (fails 1% gate) | `2.28e-2` | `1.78e-1` | **`80,112` / `1.42e-4`** (**212× tighter**) |
| `mid_box` (E15) | `1.22e-1` (0) | `240,775` / `8.48e-3` | `4.14e-3` | `1.35e-1` | **`168,833` / `1.17e-4`** (**73× tighter**) |
| `mid_tube` (E15) | `6.26` (0) | `62,660` / `1.91e-4` | `5.36e-4` | `2.79e-3` | **`48,687` / `1.85e-6`** (**103× tighter**) |
| `outer_box` (E25) | `17.4` (0) | `71,188` / `3.24e-4` | `4.07e-3` | `2.61e-2` | **`56,163` / `9.74e-6`** (**33× tighter**) |
| `outer_tube` (E25) | `192.9` (0) | `46,429` / `3.13e-4` | `3.08e-3` | `2.51e-3` | **`36,833` / `1.13e-5`** (**28× tighter**) |

On regular tubes (`mid_tube`, `outer_tube`), `DPRKN8` divergence from the `1e-12` reference remains **10–100× below** `DOP853 1e-5` and its `0.98e-5` noise baseline across all 200 periods; on chaotic box orbits (`imbh_box`, `mid_box`, `outer_box`), Lyapunov divergence saturates identically to the `0.98e-5` noise baseline while `DPRKN8` stays cleanly inside the `rmin` IMBH sphere with zero failures.

![Real omega Cen trajectories before and after](../../experiments/fitstat/dprkn8/figs/fig02_trajectories_before_after.png)
![Energy conservation and divergence over 200 periods](../../experiments/fitstat/dprkn8/figs/fig03_conservation_and_divergence.png)

### 2c. Orbit-Level Observables: Phase-Locked T1x (`fig04_t1x_observables`)

Across 8 energy shells (`E01, E03, E06, E10, E15, E20, E25, E30`) × 2 families (`orblib`, `orblibbox`) × 20 bundles (`8,640` dithers per integrator) on `012_002` at PSF=0 (`batch1/t1x_summary.json`):

| Observable | `DOP_new vs 0de7c1c` | Total `CODE / NOISE_DOP` (bundle) | Total `CODE / NOISE_DOP` (coherent) | Total `NOISE_RKN / NOISE_DOP` |
|---|---|---|---|---|
| **LOSVD** | `0.00` | **1.116** | **1.317** | **0.841** (−16% noise) |
| **PM** | `0.00` | **1.121** | **1.336** | **0.794** (−21% noise) |
| **qgrid** | `0.00` | **1.102** | **1.233** | **0.750** (−25% noise) |

- **Retries across all 8,640 dithers**: **`0`** for `DPRKN8` vs **`154`** for `DOP853` (`143` box + `11` tube).
- **Per-shell structure**: On chaotic box shells (`E15–E30`), `CODE / NOISE_DOP` sits at `0.96–1.16`. On inner regular tubes (`E01–E15`), absolute `CODE` $L_1$ is tiny (`1.7–2.6 × 10^-3`, 10–40× smaller than chaotic boxes), `NOISE_RKN` is **2–5× smaller** than `NOISE_DOP`, and the larger `CODE / NOISE_DOP` ratio (`4.4–6.6`) reflects `DPRKN8` removing `DOP853`'s systematic `-0.2–0.3%` secular energy drift (`|dE|` drops 100× from `2–3e-3` to `2–3e-5`).

![Phase-locked T1x orbit-level observables and energy conservation](../../experiments/fitstat/dprkn8/figs/fig04_t1x_observables.png)

### 2d & 2e. Full 45k-Orbit Production Libraries & Statistical Acceptance (`fig05_library_and_seeds`)

At exact production settings (`dithering=3`, `sampling=50,000`, `200` periods, `accuracy=1.0d-5`, `qgrid_light_only=true`, `admm_polish_gap=1e-6`), we ran 3 seeds (`4242, 4243, 4244`) × `{DOP853, DPRKN8}` in ABBAAB interleaved order on both `012_002` (best-fit model, $q=0.588$, $M_{\rm BH}=1.65\times 10^4\,M_\odot$) and `m06` (`orblib_002_002`, low-$q=0.238$, $M_{\rm BH}=3.56\times 10^4\,M_\odot$), plus one tight-tolerance **`DOP853 @ 1.0d-7`** ground-truth run on `m06` (`batch2/{012_002_summary,m06_summary,m06_ref_1e7}.json`; every run verified `per_dataset_residual = -0.00`).

#### `012_002` (Best-Fit Model — 6 Runs, ABBAAB on `astro-node-12`)

| Quantity | `DOP853 @ 1e-5` ($n=3$) | `DPRKN8 @ 1e-5` ($n=3$) | Mean $\Delta$ (`RKN - DOP`) | Status |
|---|---|---|---|---|
| **$\chi^2_{\rm kin}$** | **`553,590.3 ± 35.4`** | **`553,576.9 ± 107.4`** | **`-13.3`** (`-0.0024%`) | **PASS** ($|-13.3| < 40.8 = 2\sigma_{\rm DOP}/\sqrt{3}$) |
| **$\chi^2_{\rm mass}$** | `33,102.3 ± 284.7` | `33,313.8 ± 50.0` | `+211.5` | **PASS** (`+0.6%`; 5.7× lower seed scatter) |
| `veldist` (MUSE) | `4,380.0 ± 5.2` | `4,384.0 ± 1.7` | `+4.0` | Within noise |
| `hst_pm` | `492,801.4 ± 21.0` | `492,784.5 ± 108.3` | `-17.0` | Within noise |
| `lvm` | `1,757.8 ± 0.9` | `1,756.1 ± 0.8` | `-1.7` | `-0.10%` |
| `gaia_pm` | `53,265.6 ± 39.4` | `53,273.3 ± 52.2` | `+7.7` | Within noise |
| `rvs` | `1,385.4 ± 5.3` | `1,379.2 ± 3.6` | `-6.3` | Within noise |
| Support $N_{\rm nz}$ / $N_{\rm eff}$ | `15,032` / `1,372.1` | `15,096` / `1,370.3` | `+64` / `-1.8` | Shell weight overlap **`0.9961`** |

#### `m06` (`orblib_002_002`, Low-$q$, High-IMBH — 6 Runs ABBAAB + `1e-7` Ground Truth on `astro-node-13`)

| Quantity | `DOP853 @ 1e-5` ($n=3$) | `DPRKN8 @ 1e-5` ($n=3$) | **`DOP853 @ 1.0d-7` (Ground Truth)** | Finding |
|---|---|---|---|---|
| **$\chi^2_{\rm kin}$** | `668,520.3 ± 539.5` (err **`-4,711`**) | **`671,107.6 ± 355.7`** (err **`-2,124`**) | **`673,231.19`** | **`DPRKN8` 2.2× closer to `1e-7` truth; 1.5× lower $\sigma_{\rm seed}$** |
| **$\chi^2_{\rm mass}$** | `97,684.5 ± 1,186.0` (err `-2,349`) | **`100,328.9 ± 804.9`** (err `+296`) | **`100,033.24`** | **`DPRKN8` matches `1e-7` truth to `0.30%`!** |
| `hst_pm` (core) | `562,235.3 ± 593.9` | `564,730.0 ± 392.8` | `567,093.8` | Entire offset is central IMBH core moving toward `1e-7` |
| `veldist` / `lvm` / `gaia_pm` / `rvs` | `4585 / 1864 / 97525 / 2311` | `4584 / 1863 / 97622 / 2308` | `4593 / 1865 / 97382 / 2297` | All 4 outer datasets match within noise |
| Retries / model | **`15,599`** | **`0`** | **`0`** | Zero energy-gate retries |
| Model ranking $\Delta\chi^2_{\rm kin}(\text{m06}-\text{012})$ | `+114,930` | **`+117,531`** | `+119,641` | Preserved and sharpened toward `1e-7` truth |

![Full 45k-orbit library parity, multi-seed acceptance, and 1e-7 tiebreaker](../../experiments/fitstat/dprkn8/figs/fig05_library_and_seeds.png)

---

## 3. Performance Analysis (`fig06_performance`)

### Direct Force-Evaluation vs Sampling/Histogramming Split (`batch1/split_summary_v2.json`)

Interleaved ABBA 2-replicate timing on `012_002` shell E15 (20 bundles = 540 dithers, `sampling=500` vs `sampling=50,000`):

| Family (E15) | Integrator | Pure ODE `s=500` CPU (`nfcn`, `ns/fcn`) | Full `s=50k` CPU (`nfcn`, `ns/fcn`) | `samp + hist` share | Pure-ODE speedup | Full `50k` CPU speedup |
|---|---|---|---|---|---|---|
| Tube (`orblib`) | `DOP853` | `11.37 s` (`53.55M`, `212 ns`) | `13.80 s` (`53.58M`, `258 ns`) | `17.6%` (`+2.43 s`) | — | — |
| Tube (`orblib`) | **`DPRKN8`** | **`7.43 s`** (`38.75M`, **`192 ns`**) | **`11.60 s`** (`41.70M`, `278 ns`) | **`35.9%`** (`+4.17 s`) | **`1.53×`** | **`1.19×`** |
| Box (`orblibbox`) | `DOP853` | `35.53 s` (`168.23M`, `211 ns`) | `48.89 s` (`167.23M`, `292 ns`) | `27.3%` (`+13.35 s`) | — | — |
| Box (`orblibbox`) | **`DPRKN8`** | **`16.04 s`** (`98.44M`, **`163 ns`**) | **`27.88 s`** (`102.35M`, `272 ns`) | **`42.4%`** (`+11.83 s`) | **`2.21×`** | **`1.75×`** |

**Root-cause diagnosis of `nfcn` vs CPU speedup**: Inside pure ODE stepping (`s=500`), `DPRKN8` is **faster per `nfcn` than `DOP853`** (`163–192 ns/fcn` vs `211–212 ns/fcn`) and achieves `1.53–2.21×` CPU speedup. The `Dense76` extra stage `k10` adds only `3.8%` `nfcn` on E15 Box (`7.1%` on E15 Tube). Full-library CPU speedup (`~1.15–1.27×`) is bounded strictly by **Amdahl's law from `bin_orbit` + dense-output histogramming** (`36–42%` of remaining Fortran orbit-library CPU, which projects $50{,}000\times 8 = 400{,}000$ mirror points/dither onto 5 datasets + `qgrid`).

### Full 45,000-Orbit Production Performance (ABBAAB Interleaved, 28 Cores = 12 Tube + 16 Box Chunks)

| Model (Host) | Integrator | `nfcn` [$10^9$] | Retries | All-6 ABBAAB `int_wall` [min] | Load-matched (`s4243+44`) `int_wall` [min] | All-6 ABBAAB CPU [core-h] | Load-matched (`s4243+44`) CPU [core-h] | Recorded 1-min load range |
|---|---|---|---|---|---|---|---|---|
| `012_002` (`Node-12`) | `DOP853` | `107.03` (`32.6T + 74.4B`) | `14,996` | `39.5` | `40.1` | `12.56` (`5.14T + 7.42B`) | `13.45` (`5.53T + 7.92B`) | `118–206` |
| `012_002` (`Node-12`) | **`DPRKN8`** | **`71.40`** (`25.5T + 45.9B`) | **`0`** | **`33.3`** (**`1.19×`**) | **`32.4`** (**`1.24×`**) | **`11.81`** (`5.25T + 6.57B`, `1.06×`) | **`11.72`** (`5.22T + 6.50B`, **`1.15×`**) | `183–222` |
| `m06` (`Node-13`) | `DOP853` | `96.72` (`33.2T + 63.5B`) | `15,599` | `39.5` | `40.6` | `13.95` (`6.08T + 7.86B`) | `14.45` (`6.33T + 8.12B`) | `130–192` |
| `m06` (`Node-13`) | **`DPRKN8`** | **`64.29`** (`25.3T + 39.0B`) | **`0`** | **`34.3`** (**`1.15×`**) | **`33.7`** (**`1.20×`**) | **`12.19`** (`5.55T + 6.64B`, **`1.14×`**) | **`11.91`** (`5.43T + 6.48B`, **`1.21×`**) | `144–200` |

*(Run 1 `s4242_dop853` on both nodes ran at load `118–130/192` before shared-node load rose to `180–222/192` SMT saturation for Runs 2–6; both all-6 ABBAAB averages and load-matched `s4243+44` averages confirm consistent wall and CPU speedups, with `1.22–1.25×` CPU speedup on box orbits and `1.06–1.17×` on tubes.)*

**Remaining principled speedup note**: Our verified zero-extra-stage `free65` ($O(h^7)_q / O(h^6)_v$) dense output uses 8 `nfcn`/step always (saving `~4–7%` `nfcn` over `Dense76`) while remaining `1.7–20×` tighter than `DOP853` at `tol=1e-5` on all 4 analytic benchmarks. For larger speedups, fusing `bin_orbit` (the `~40%` non-ODE share) in C++/SIMD (built directly on top of `Dense76` in `feature/production` commit `83495e9`) yields far larger gains than trimming `k10`.

![Production 45k-orbit performance, CPU breakdown, and interleaved wall time](../../experiments/fitstat/dprkn8/figs/fig06_performance.png)

---

## 4. What Was Not Checked

- **Other grid points beyond `012_002` and `m06`**: Only the best-fit model (`012_002`) and the most chaotic low-$q$, high-IMBH model (`m06`) were run as full 45k-orbit multi-seed libraries; intermediate geometries were not run end-to-end.
- **Rotating-bar accuracy**: `Omega != 0` was verified to emit the warning and fall back byte-identically to `DOP853`; `DPRKN8` is intentionally restricted to `Omega == 0`.
- **Standalone C++ fused `DPRKN8 + bin_orbit` engine (`83495e9`)**: This report validates the Fortran `dprkn_integrators.f90` `Dense76` implementation (`2cf9d29` / `9a9a63d`); any C++ port must be parity-checked independently against it.
- **Tolerances tighter than `1e-5` in full 45k-orbit `DPRKN8` production**: Only `DOP853 @ 1.0d-7` was run as the full-library `m06` ground-truth tiebreaker (`DPRKN8 @ 1e-12` was verified on single orbits in Test 2b and analytic potentials in Test 2a).

---

## 5. Artifacts & Reproducibility

- **DYNAMITE code**: `pjs902/dynamite` branch `feature/dprkn8` (`2cf9d29`), merged into `feature/production` as `9a9a63d` (rebased tip `d570e57`).
- **Validation scripts & data** (`experiments/fitstat/dprkn8/`):
  - `analytic_tol_sweep.csv`, `analytic_fixed_h.csv`, `plot_analytic.py`
  - `batch1/{parity_summary.json,t1x_summary.json,split_summary_v2.json}`, `batch1/traj_out/traj_summary.csv`, `plot_trajectories.py`, `plot_t1x.py`
  - `batch2/{012_002_summary.json,m06_summary.json,m06_ref_1e7.json}`, `plot_batch2.py`, `plot_summary.py`
  - Node batch drivers: `experiments/fitstat/node_workspace/dprkn8/`
- **Figures** (`experiments/fitstat/dprkn8/figs/`): `fig00_dprkn8_summary.{png,pdf}`, `fig01_analytic_convergence.{png,pdf}`, `fig02_trajectories_before_after.{png,pdf}`, `fig03_conservation_and_divergence.{png,pdf}`, `fig04_t1x_observables.{png,pdf}`, `fig05_library_and_seeds.{png,pdf}`, `fig06_performance.{png,pdf}`.
