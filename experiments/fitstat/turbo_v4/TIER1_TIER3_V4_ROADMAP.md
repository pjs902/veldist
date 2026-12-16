# Tier 1 + Tier 3 Prototyping Report & `dynamite-turbo v4` Roadmap

> **Strict production boundary respected:** Zero edits or recompilations were made to `$W/dynamite-turbo` or live `$W/dr4std/grid/NGC5139_output/` while Paper-1 `dr4grid` runs. All prototypes were benchmarked in isolated scratch (`$W/turbo-v4-proto` on `astro-node-12`, now cleaned down to `6.1 MB` of scripts/JSON summaries) with no GPU code.

---

## 1. Verified Wins Ready for `dynamite-turbo v4` (Staged in `v4_patches/`)

### Tier 1A — Exact-Float64 NNLS Acceleration (Bit-Exact, $\Delta\chi^2 = 0.000000$)
1. **Zero-Copy C/OpenMP Tiled Proper-Motion Block Packer** ([pack_strided_pm_tiled.c](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/v4_patches/pack_strided_pm_tiled.c), validated in [bench_tier1a_zerocopy.py](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/bench_tier1a_zerocopy.py)):
   - Eliminates the hidden single-threaded `11.4 GiB × 11` strided copy at `weight_solvers.py:2426` (`orb_kins.reshape(n_orbs, -1)`).
   - **Measured speedup:** **`36.16×`** (`43.95 s → 1.22 s` on `5.58 GB` block; `~362 s → ~26.7 s` on full `hst_pm`, saving **`~335 s/solve`**).
   - **Memory:** **`−11.4 GiB` peak RSS** (`50 GiB → ~38.6 GiB`).
   - **Accuracy:** Bit-exact (`max_err = 0.0e+00`).
2. **C-Contiguous Intrinsic-Mass Sparse `dsyrk` + Removing `<512`-Row Cliff** (validated in [tier1a_results.json](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/results/tier1a_results.json)):
   - Setting `sp_thresh = 3500–4000` (avoiding `sp_thresh = 6500`, which regressed `1,040.8 s → 1,158.8 s`) and keeping intrinsic-mass chunks C-contiguous cuts `int_dsyrk` from `113.5 s → 38.7 s` (**`2.93×`**, saving **`~75 s/solve`**), $\Delta\chi^2_{\rm kin} = 0.000000$.
3. **Fork-Safe OpenMP / MKL Subprocess Isolation** (already deployed in [active_gp_inference.py](file:///Users/pesmith/research/veldist/experiments/fitstat/inference/active_gp_inference.py), to be ported into `PooledModelIterator`):
   - Strips inherited `KMP_INIT_AT_FORK`, `KMP_DUPLICATE_LIB_OK`, `KMP_BLOCKTIME`, `GOMP_SPINCOUNT`, `KMP_AFFINITY`, `OMP_PROC_BIND`, `GOMP_CPU_AFFINITY` before spawning `PooledModelIterator`, preventing the `libiomp5` post-fork `__kmp_join_barrier` deadlock caught in production on `r3`.
- **Combined Tier 1A NNLS impact:** Saves **`~410 s/solve`** (`~6.8 min/solve`), cutting 3-way concurrent NNLS from `15.3 min` (`v3`) to **`~7–8.5 min`** (`~1.8–2.2×` faster) and solo NNLS from `8.9 min` to **`~3–4 min`**.

### Tier 1B — `DPRKN8` 8th-Order FSAL Runge–Kutta–Nyström Integrator
([dprkn_integrators.f90](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/v4_patches/dprkn_integrators.f90), guarded by `if (Omega == 0.0_dp)` so rotating/barred potentials automatically fall back to `DOP853`):
- **8 new force evaluations/step** (vs `15` in `DOP853` with `IOUT=2`), zero-extra-force hoisted quintic/cubic Hermite dense output, and Hairer/Gustafsson PI step-size control (`beta = 0.04`).
- **3-Family CPU-Timed Ablation (`16,200` dithers, [tier1b_v2_results.json](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/results/tier1b_v2_results.json)):**
  - `inner_tube_200`: `115.76 s → 97.54 s` (**`1.19×`**, rej `26.4% → 13.6%`, `32 → 0` retries).
  - `inner_box_200`: `151.14 s → 104.02 s` (hoist, **`1.45×`**) / `110.06 s` (PI, **`1.37×`**, `310 → 0` retries).
  - `mid_box_200`: `394.82 s → 174.67 s` (**`2.26×`**, rej `29.7% → 17.0%`, `549 → 0` retries).
  - **Total across 3 families:** `661.72 s → 382.27 s` (**`1.73×` CPU speedup**, `2.886B → 1.408B` `nfcn`, `891 → 0` retries).
- **Full End-to-End 45,000-Orbit ω Cen Validation ([e2e_dprkn8_summary.json](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/results/e2e_dprkn8_summary.json)):**
  - 16-core integration wall: `197.1 s → 95.9 s` (**`2.06×`**).
  - Summed chunk wall / CPU: `1,944.5 s → 1,230.9 s` wall (**`1.58×`**) / `1,145.1 s` CPU (**`1.70×`**; tubes `1.24×`, boxes **`1.86×`**).
  - Force evaluations (`nfcn`): **`6.050B → 2.327B` (`2.60×` fewer**; tubes `1.79×`, boxes **`3.07×`**).
  - Retries / failed orbits: **`14,638 / 0` → `0 / 0`**.
  - Science equivalence: `DOP853` `kinchi2 = 639,328.1` vs `DPRKN8` `639,593.4` (**`Δkinchi2 = +265.3`**, below `474.4` pure RNG seed jitter at `dithering=1` and `~5×` below `±1,302` production MC jitter).
- **Post-`DPRKN8` `eu-stack` profile (next v4.1 target):** `33.3%` `histogram_boxed_store_fused`, `25.8%` `ip_accel` (down from ~75%), `6.7%` external `hunt_` in `qgrid_store` (easy inline binary-search bonus), `7.5%` `integrator_find_orbtype + memmove`.

---

## 2. Tier 3 Prototyping Outcomes (Honest Verdict — What Worked vs Rejected)

### Tier 3B — Intrinsic Mass Uncertainty Floor (`eim`-Floor) Sweep ([tier3b_eim_summary.json](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/results/tier3b_eim_summary.json))
Tested on identical `m00` (`dithering=1`) orbit libraries across two independent RNG seeds (`Seed A` vs `Seed B`):

| `floor_rel` | `kinchi2` (`A / B`) | `|Δkin_AB|` (seed noise) | `mass_eff` (`A`) | `mass_core` (99.95% mass) | `core_p95` | `nnz` | Solve Wall (`A / B`) | ADMM status |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| `0.0` | `639,328.1 / 639,802.5` | `474.4` | `237,355.5` | `91,871.4` | `6.15%` | `13,021` | `375.8 s / 300.8 s` | Converged |
| `1e-6` | `638,281.9 / 638,521.8` | `239.9` (`2.0×`) | `111,313.1` | `84,109.0` | `5.88%` | `12,059` | `768.2 s / 711.3 s` | Converged |
| **`1e-4`** | **`625,562.3 / 625,683.3`** | **`121.0` (`3.9×`)** | **`57,103.4`** | **`51,551.0` (`−44%`)** | **`4.67%`** | **`10,152`** | `1,041.4 s / 1,018.6 s` | **Converged** |
| `1e-3` | `624,942.3 / 624,879.7` | `62.7` (`7.6×`) | `46,391.3` | `63,433.9` | `5.34%` | `8,735` | `1,029.3 s / 918.2 s` | Hit 4000-iter cap |
| `1e-2` | `623,844.1 / 623,687.2` | `156.9` (`3.0×`) | `40,592.1` | `206,906.8` | `9.11%` | `6,959` | `1,062.0 s / 946.7 s` | Hit 4000-iter cap |

- **Verdict:** **`floor_rel = 1e-4` is a genuine scientific & noise-reduction win** (cuts seed-to-seed MC noise **`3.92×`**, improves `99.95%` stellar core mass fidelity by **`43.9%`**, and lowers `kinchi2` by `−13,766` by stopping ultra-empty edge cells holding `<0.05%` of light from hijacking `61%` of mass $\chi^2$).
- **Caveat / Deployment:** Slows ADMM `~3×` (removing the `1e14` decoupling of edge orbits increases Gram coupling) and changes the objective function—strictly **post-Paper-1 / Paper-2 / future-grid** material, never mixed mid-grid into Paper 1.

### Rejected / Dead-End Prototypes (Documented So Never Repeated)
| Prototype | Result | Why Rejected |
|---|---|---|
| **Tier 3A Multi-Fidelity (`dithering=1` at 45k orbits)** ([tier3a_real_dith1_results.json](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/results/tier3a_real_dith1_results.json)) | `18.3 min/model` @ 16c, linear residual RMS `14,083` (`ρ = 0.943`) | $O(N_{\rm orb}^2)$ NNLS still dominates at 45k orbits; `14k` LF→HF residual is `~10×` larger than basin width. (Would only work with a *smaller* $N_{\rm orb}$ LF library, e.g. `15k` orbits.) |
| **`lazy_dop853`** ([tier1b_results.json](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/results/tier1b_results.json)) | `0.83–1.08×` (`2.7–8.7%` `nfcn` reduction) | Negligible gain vs `DPRKN8`'s `2.60×` `nfcn` cut. |
| **`DPRKN6FM`** ([tier1b_results.json](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/results/tier1b_results.json)) | `1.05×` on `mid_box` (`851 s`, `1,200` retries) | 6th order loses to 8th order on plunging box orbits at `tol = 1e-6`. |
| **`float32` B-spline / fast-log / 8-wide gather SIMD** | `0.97×` / `0.91×` / `0.61×` | Memory/gather overhead outweighs arithmetic savings on `ip_accel`. |
| **`sp_thresh = 6500`** ([tier1a_results.json](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/results/tier1a_results.json)) | `1,158.8 s` vs `1,040.8 s` at `sp_thresh = 4000` | Dense `dsyrk` threshold too high; `3500–4000` is optimal. |

---

## 3. Projected `dynamite-turbo v4` End-to-End Performance (NO GPU)

| Pipeline Stage | Split Legacy (R1) | Pooled Legacy (R2) | **`dynamite-turbo v3` (Live)** | **`dynamite-turbo v4` (Projected)** |
|---|---:|---:|---:|---:|
| Orbit integration (`CPU-h/model`) | `~55–65` | `~30–40` | `7.96` | **`~4.6–5.0`** (`DPRKN8`) |
| Exact-float64 NNLS (`CPU-h/model`) | `~20` | `~18` | `4.88` | **`~2.3–2.6`** (Tier 1A) |
| **Total amortized (`CPU-h/model`)** | `~75–85` | `~48–58` | **`12.84`** | **`~7.0–7.5` (`1.7–1.8×` vs v3)** |
| **12-model BAPE round @ 64 cores** | `36.9 h` | `13.7 h` | **`2.41 h`** (`12.0 min/mod`) | **`~1.35–1.50 h` (`~6.8–7.5 min/mod`)** |
| **12-model BAPE round @ 128 cores** | — | — | `~1.35 h` (`6.7 min/mod`) | **`~0.75–0.85 h` (`~3.8–4.2 min/mod`)** |
| **Peak NNLS RSS / worker** | `~50 GiB` | `~50 GiB` | `~50 GiB` | **`~38.6 GiB` (`−11.4 GiB`)** |

---

## 4. Drop-In Landing Checklist (Apply ONLY After `dr4grid_bape_n11_r5` Finishes!)

1. **Confirm live Paper-1 grid is finished** (`$W/logs/dr4grid_bape_n11_r5.exit` exists, `0` active `orblib_new_mirror` / `active_gp_inference` processes).
2. **Tag/backup `$W/dynamite-turbo` at `v3-paper1-final`** before touching a single line.
3. **Land Tier 1A (C + Python):**
   - Append [pack_strided_pm_tiled.c](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/v4_patches/pack_strided_pm_tiled.c) to `dynamite/_fast_orblib.c`, recompile `_fast_orblib.so` (`-O3 -march=native -fopenmp -shared -fPIC`), expose `pack_strided_pm_chunk_f32_to_f64` in `_fast_orblib.py`.
   - Wire zero-copy PM chunk packing + C-contiguous intrinsic-mass sparse `dsyrk` (`sp_thresh = 4000`, no `<512` row cliff) into `dynamite/weight_solvers.py`.
   - Port the `KMP_INIT_AT_FORK` env-strip guard into `PooledModelIterator`.
   - **Gate test:** Verify `Δkinchi2 = 0.000000` and `max |Δw| < 1e-12` on a completed `iter 6` model.
4. **Land Tier 1B (Fortran):**
   - Add [dprkn_integrators.f90](file:///Users/pesmith/research/veldist/experiments/fitstat/turbo_v4/v4_patches/dprkn_integrators.f90) to `legacy_fortran/`, add `dprkn_integrators.o` to `Makefile`, and dispatch `dprkn8_integrate` in `orblib_f_new_mirror.f90` **strictly guarded by `if (Omega == 0.0_dp)`** (with `DOP853` fallback for rotating/barred potentials).
   - **Gate test:** Full 45,000-orbit ω Cen model (`0` retries, `0` failed, `|Δkinchi2| < 500` vs `v3` `DOP853`) + rotating-bar unit test confirming `Omega != 0` still takes `DOP853`.
5. **Optional v4.1:** Inline binary search replacing external `hunt_` inside `qgrid_store` (`~5%` bonus), and keep `eim`-floor (`1e-4`) as an opt-in config flag for Paper-2 / future grids.
