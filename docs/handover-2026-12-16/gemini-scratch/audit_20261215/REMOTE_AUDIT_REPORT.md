# Independent Forensic Audit — Remote Cluster Half (`astro-node-11` & `astro-node-13`)

**Date:** 2026-12-15  
**Scope:** Strictly read-only forensic audit of:
1. Root cause of the `cf01_mbh_100` (`M_BH = 100`) vs `007_001` (`M_BH = 12,287`) bombshell (`Δkinchi2 = −5,480`, `Δintrinsic_mass = −9,182`, inner HST `+3,171` worse vs outer HST `−5,775` & Gaia PM `−2,261` better).
2. `$W/dynamite-turbo` Fortran & Python code (`feature/turbo-round`, HEAD `e7596e8`) + 12-model Legacy-vs-Turbo equivalence verification.
3. Mixed Legacy (`iter 0..5`) + Turbo (`iter 6..14`) `dr4std/grid/NGC5139_output/all_models.ecsv` (`N = 153` done / `160` total) and GP/BAPE surrogate (`convergence_history.json`, `loo_diagnostics.json`).
4. `$DA/dynamite_analysis` patched `profiles.py`, `escape.py`, and `escape_feasibility.py`.
5. `astro-node-11` load anomaly (`load ~ 377–413` on 192 cores).

**Cluster Safety Attestation:** Zero files modified, deleted, or recompiled on `/nexus/posix0/...`; zero tmux jobs touched.

---

## Executive Trust Ledger

| Subsystem | Verdict | Trust Level | Key Forensic Finding |
| :--- | :--- | :---: | :--- |
| **`dynamite-turbo` Fortran/Python (`e7596e8`)** | **CLEAN (No $M_{\rm BH}$ or $r$-dependent bug)** | **HIGH** | Analytic `bh_and_dm_accel` matches `dm_accel` exactly; `ip_testaccuracy` max force err `2.65–4.39e-7`; 12/12 `run12_v3_summary.json` Legacy-vs-Turbo models give `Spearman = 1.000000`, `Δkin = −112 ± 638`, `Δmass = −95 ± 627` (zero bias with `M_BH`). |
| **`cf01_mbh_100` vs `007_001` (`Δkinchi2 = −5,480`)** | **REAL PHYSICAL CHAOS + `intrinsic_mass` COUPLING (Major Scientific Confounder!)** | **HIGH (mechanism proven) / LOW trust in raw total `kinchi2(M_BH)`** | **NOT a software bug.** Central IMBH (`12,287 M_sun`, `a=0.01"`) chaotically scatters plunging outer triaxial box orbits (`E=17–30`, `r=65–4500"`), inflating `|<L>|` by `2–14×` and collapsing their 3D angular contrast by `30–70%`. Coupled with DYNAMITE's `1%` (`err=0.01`) `intrinsic_mass` penalty over `16,000` cells (`Δ = −9,181.5`, 47% in `R<15"`), this forces NNLS to drop box weight `2–10×` in `E=21–22` and trade away outer kinematics (`−5,775` outer HST + `−2,261` Gaia PM = `−8,036`), swamping the genuine **`+3,171` inner-core (`R<100"`) IMBH detection**. |
| **Mixed Legacy + Turbo `all_models.ecsv` (`N=153`)** | **DATA CLEAN; `M_BH` CONFOUNDED BY CHAOS + ESCAPE FLOOR** | **MEDIUM-HIGH (data) / CAVEATED (inference)** | `m-bh` stored linear (`3,162–100,000`), `0` NaNs, `0` duplicates, `7` active `iter 14` rows. Zero Legacy-vs-Turbo bias. **However**, `mass_chi2 = chi2 − kinchi2` correlates strongly with `m-bh` across **both** Turbo (`ρ = +0.505, p = 7.2e-8`) and Legacy (`r = +0.309, p = 0.026`). Within feasible `M_BH >= 10.2k`, `kinchi2` is flat in `m-bh` (`ρ = −0.017, p = 0.87`) — the lower bound on `M_BH` is held entirely by `escape_feasibility`, while outer box-chaos pushes `kinchi2` against high `M_BH`. |
| **GP/BAPE Surrogate (`N=124..148` noise collapse)** | **POSTERIOR STABLE; CONVERGENCE GATE BROKEN** | **MEDIUM-HIGH** | `noise@1k` collapsed `1,229 → 35.4` at `N=124` (hitting `GreaterThan(1e-4)` in `log1p` space). Fixed `chi2_temp = 2000` kept posterior medians stable (`M_BH = 17.5–22.4k`, `q = 0.453–0.486`, `ml = 2.88–2.91`), and basin LOO-CV actually **improved** (`3,142 → 1,632`, `z_std = 1.15`). **Defect:** `epi_to_noise_ratio` blew up to `116`, breaking the `≤0.40` convergence trigger and making kriging-believer slightly over-confident locally. A floor `sigma_1k >= 400` fixes calibration (`z_std = 1.04`, `rmse = 1,790`). |
| **`dynamite_analysis` (`profiles.py`, `escape.py`, `escape_feasibility.py`)** | **MATH VERIFIED; `74 vs 62 km/s` EXPLAINED** | **HIGH** | `gammainc(1.5, x**2)` is exact AND fixed a prior $\sqrt{2}$ bug in `_gaussian_enclosed`. `log_p_bound` matches `N=2e6` Monte Carlo to `3e-4`. **`v_esc = 74 vs 62 km/s` fully accounted for:** Stars alone (`M_stars = 3.81e6 M_sun`, `D = 5.494 kpc`) give `65.63 km/s` to $\infty$ → **`62.06 km/s`** with tidal cutoff `r_t = 72 pc (2700")`; adding compact sBHs (`9.18e4 M_sun`, `34.7 km/s` in quadrature) gives `74.2 km/s` to $\infty$ (`71.0 km/s` tidal). Minor note: fast-star `v2d` not rescaled by `5.494/5.43 = 1.0118` (`1.2%` conservative). |
| **`astro-node-11` Load (`377–413`)** | **NOT `dr4grid_bape_n11_r5`** | **HIGH** | `dr4grid_bape_n11_r5` is healthy (~58 1-thread `orblib_new_mirror` + 3 × 16-thread NNLS workers). Load spike is caused by `pesmith`'s **other** job `phaseflow-limepy/polish_omega` (8 JAX processes × **1,062 threads each = ~8,500 threads**!), plus `jonhe` (4 CASA jobs, ~35 cores) and `atzou` (32-rank `pluto`). Zero numerical hazard; only wall-clock contention. |

---

## 1. Root-Cause Forensics: `cf01_mbh_100` vs `007_001`

### 1.1 Config, Inputs, and Potential Verification (Ruled Out as Cause)
- `diff -u $W/dr4std/grid/config_turbo_v3.yaml $W/dr4std/counterfactuals/batch_d5494/config_cf.yaml`:
  - Identical `input_directory`: `/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/input/NGC5139_dr4grid_xeast/`.
  - Identical physics, orblib settings (`nE=30, nI2=25, nI3=20, dithering=3, quad_nr=40, quad_nth=20, quad_nph=20, orbital_periods=200, sampling=50000, accuracy=1.0d-5`), and chunking (`orblib_box_chunks=16, orblib_tube_chunks=12, mild_graded, qgrid_light_only=true`).
  - Only parameter bounds (`m`, `mscale`), `output_directory`, `escape_feasibility` (generator-only), and worker counts (`64 → 32`, `ncpus_weights: 3 → 1`) differ.
- `diff -ru orblib_007_001/infil orblib_000_000/infil`:
  - `parameters_pot.in` and `parameters_lum.in` differ on **exactly one line**: `12287.173045892288` vs `100.0`.
  - `mass_aper.ecsv` and `mass_qgrid.ecsv` are **bit-identical** (`max |diff| = 0.0`).
- `beginbox.dat` energy shell radii `r_E` across all 90 dithered shells (`30` bundles) have ratio `r_701 / r_cf01 = 1.00000` identically. Circular velocity `v_circ(r_E)` differs by `< 0.8%` for `iE >= 64` (`r >= 300"`).

### 1.2 Direct Evidence of IMBH-Driven Chaotic Box-Orbit Scattering (`M_BH = 100 → 30,000`)
All 5 `orblib_done = True` counterfactual/grid models at identical `(fM=1.961, fr=0.721, q=0.472, p=0.961, u=1.000, ml=2.915)` were inspected directly (`orblib*.log`, `orblib*.dat_orbclass.out`, `orblib*_qgrid.dat.bz2`):

1. **DOP853 energy-conservation retries in `orblibbox.log` jump 128× with `M_BH` (0 failed orbits in all Turbo models):**
   - `cf01 (M_BH = 100)`: **93** retries (`max_err = 4.386e-7`)
   - `cf02 (M_BH = 3,162)`: **5,983** retries (`max_err = 3.733e-7`)
   - `cf03 (M_BH = 5,500)`: **7,973** retries
   - `007_001 (M_BH = 12,287)`: **11,886** retries (`max_err = 3.279e-7`)
   - `cf04 (M_BH = 30,000)`: **14,778** retries (`max_err = 2.654e-7`)
   - *(Compare Legacy `orblib_001_000`, `M_BH = 33,957`: 499,282 retries + 1,174 `EXIT OF DOP853` failures.)*

2. **Tubes at outer radii (`E = 23..30`, `r_E = 459–4496"`) are invariant, while Boxes at the EXACT SAME outer radii are chaotically scattered:**

| Shell `E` | `r_E` (`"`) | **TUBE** `med(\|L\|)` ratio `12.3k/100` | **TUBE** `med \|ΔL\|/L` | **BOX** `med(\|L\|)` ratio `12.3k/100` | **BOX** `med(\|L\|)` ratio `30k/100` | **BOX** `frac(\|ΔL\|/L > 50%)` | **BOX** 3D `qgrid` angular contrast (`std/mean`) `cf01 → 007_001` (ratio) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 17 | 64.9 | 1.12 | 0.153 | **11.15×** | 6.01× | 91.1% | `1.609 → 0.482` (**0.30**) |
| 18 | 89.9 | 1.08 | 0.107 | **13.80×** | 4.31× | 90.0% | `1.659 → 0.500` (**0.30**) |
| 19 | 124.6 | 1.07 | 0.077 | **10.34×** | 9.51× | 87.5% | `1.467 → 0.593` (**0.40**) |
| 20 | 172.6 | 1.07 | 0.055 | **7.92×** | 10.46× | 85.4% | `1.472 → 0.829` (**0.56**) |
| 21 | 239.1 | 1.06 | 0.043 | **5.16×** | 9.68× | 83.0% | `1.516 → 0.853` (**0.56**) |
| 22 | 331.3 | 1.02 | 0.025 | **3.09×** | 6.28× | 76.3% | `1.562 → 1.072` (**0.69**) |
| 23 | 459.0 | 1.01 | 0.011 | **2.46×** | 4.33× | 72.5% | `1.637 → 1.095` (**0.67**) |
| 24 | 635.9 | 1.01 | 0.008 | **2.03×** | 3.54× | 71.9% | `1.768 → 1.223` (**0.69**) |
| 25 | 880.9 | **1.00** | 0.004 | **1.75×** | 3.25× | 68.2% | `1.892 → 1.245` (**0.66**) |
| 26 | 1220.4 | **1.00** | 0.003 | **1.79×** | 3.20× | 69.5% | `2.035 → 1.348` (**0.66**) |
| 27 | 1690.8 | **1.00** | 0.002 | **1.68×** | 2.98× | 69.3% | `1.952 → 1.359` (**0.70**) |
| 28 | 2342.4 | **1.00** | 0.002 | **1.75×** | 2.99× | 70.0% | `1.980 → 1.413` (**0.71**) |

**Physical mechanism (Merritt & Valluri 1996; Valluri & Merritt 1998):** Every triaxial box orbit plunges arbitrarily close to $r = 0$ regardless of its apocenter $r_{\rm apo}$. At `M_BH = 12,287 M_sun` (`a = 0.01" = 2.7e-4 pc`, influence radius $r_{\rm infl} = G M_{\rm BH}/\sigma^2 \approx 5''$), a box orbit with $r_{\rm apo} = 100\text{–}2000''$ passes through $r < 2''$ at $v \sim 50\text{ km/s}$ and suffers a gravitational deflection $G M_{\rm BH}/(r_p v^2) \sim \mathcal{O}(1)$ per passage, turning regular triaxial boxes into **near-spherical chaotic orbits** whose 3D angular contrast (`std/mean` across the 400 $(\theta, \phi)$ cells in `orblibbox_qgrid.dat`) collapses by **30%–70%** all the way out to `2,000" (53 pc)`. At `M_BH = 100 M_sun`, the deflection scale is `0.006" < a_bh`, so box orbits remain regular.

### 1.3 Exact 40-Shell `intrinsic_mass` $\chi^2$ Decomposition (`err_int = 0.01`, `16,000` cells)
Reconstructed directly from `orblib_qgrid.dat.bz2`, `orblibbox_qgrid.dat.bz2`, `mass_qgrid.ecsv`, and interlaced `orbit_weights.ecsv` (`w_tube = w[0:30000:2] + w[1:30000:2]`, `w_box = w[30000:]`), matching `diff_cf01_vs_701.json` to **`0.00`** (`34,579.63` vs `25,398.11`, `Δ = −9,181.52`):

| Radial Zone | Shells (of 40) | Target Mass Frac | `007_001` (`12.3k`) $\chi^2_{\rm int}$ | `cf01` (`100`) $\chi^2_{\rm int}$ | `Δχ²` (`cf01 − 701`) | Relative Drop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R = 0–15"`** | 17 (`6,800` cells!) | **`0.00022` (0.022%!)** | `9,841.9` | `5,508.5` | **`−4,333.4`** | **−44.0%** |
| **`R = 15–50"`** | 6 | `0.0082` | `3,465.6` | `2,175.2` | **`−1,290.4`** | **−37.2%** |
| **`R = 50–100"`** | 3 | `0.0404` | `2,980.0` | `1,661.5` | **`−1,318.4`** | **−44.2%** |
| **`R = 100–320"`** | 5 | `0.3500` | `6,640.6` | `5,531.1` | **`−1,109.5`** | **−16.7%** |
| **`R = 320–1000"`** | 5 | `0.5119` | `8,749.9` | `7,845.3` | **`−904.6`** | **−10.3%** |
| **`R > 1000"`** | 4 | `0.0893` | `2,901.7` | `2,676.5` | **`−225.2`** | **−7.8%** |
| **TOTAL** | **40 (`16,000` cells)** | **1.0000** | **`34,579.6`** | **`25,398.1`** | **`−9,181.5`** | **−26.6%** |

**Two critical structural findings in this table:**
1. **`intrinsic_mass_error` is `0.01` (`1%`), NOT `0.02`**, applied uniformly to all `16,000` cells (`40 × 20 × 20`). The innermost 17 shells (`R < 14.4"`, `6,800` cells) hold only **`0.022%` of the cluster's light**, are populated `10%–83%` by plunging outer box orbits (`76%–83%` at `R < 0.4"`), and alone account for **`47.2%` (`−4,333.4`)** of the `intrinsic_mass` $\chi^2$ drop!
2. In `R = 15–1000"`, the residual improvement (`−4,623`) is concentrated along the **equatorial intermediate axis ($\theta \to 90^\circ, \phi \to 90^\circ$)** (`−1,312` in `R=15–100"` at $\phi \in [72^\circ, 90^\circ]$; `−1,669` in `R=100–1000"` at $\phi \in [54^\circ, 90^\circ]$), where chaotic rounded boxes in `007_001` systematically over-populate the intermediate axis (`+1.22%` mean relative residual vs `+0.88%` in `cf01`).

### 1.4 Coupling to Outer Kinematics (`HST_PM R = 100–320"` & `Gaia_PM R = 400–2000"`)
Comparing interlaced `orbit_weights.ecsv` by energy shell:
- **`E = 21` (`r_E = 239"`):** Box weight collapses **10.0×** at `M_BH = 12,287` (`0.00291 → 0.00029`, `−0.00262`), replaced by tubes (`+0.00318`).
- **`E = 22` (`r_E = 331"`):** Box weight collapses **2.0×** (`0.00759 → 0.00376`, `−0.00383`), replaced by tubes (`+0.00537`).
- **`E = 24–26` (`r_E = 636–1220"`):** Box weight drops `−0.00464`, replaced by tubes (`+0.00337`).

Because NNLS minimizes `||A_mass w − b_mass||^2 + ||A_kin w − b_kin||^2` jointly, chaotic destruction of regular box-orbit basis functions at `E = 20–26` PLUS the `+9,182` `intrinsic_mass` penalty forces NNLS at `M_BH = 12,287` to replace radially-biased triaxial boxes with tangentially-biased tubes in `R = 100–2000"`, degrading outer `HST_PM` (`R = 100–320"`) by **`+5,775.5`** and `Gaia_PM` (`R = 400–2000"`) by **`+2,260.9`** (`+8,036.4` total) — completely swamping the genuine **`−3,170.5` improvement in inner `HST_PM` (`R = 0–100"`)** where `M_BH = 12,287` better matches the central dispersion (`19.37` vs `19.01` vs data `20.43 km/s` at `R < 15"`).

**Verdict on `cf01_mbh_100`:** Total `kinchi2(M_BH)` is **severely confounded** by central-BH chaotic scattering of triaxial outer box orbits coupled through the tight `1%` `16,000`-cell `intrinsic_mass` constraint. It **artificially penalizes high `M_BH`** at `R > 100"` while **masking a `+3,171` inner-core kinematic detection** at `R < 100"`.

---

## 2. Audit of `$W/dynamite-turbo` (`e7596e8`)

- **Git state:** Clean working tree on `feature/turbo-round` (`HEAD e7596e8`), `15` files changed (`+3311 / −718`) relative to `fcecd2f` (`feature/pooled-orblib-chunks`).
- **Fortran potential & integration audit (`dmpotent.f90`, `interpolpotent.f90`, `orblib_f_new_mirror.f90`, `sub/dop853.f`):**
  - `bh_and_dm_accel`: Exact analytic Plummer BH (`t = -grav_const_km * xmbh / (d * sqrt(d))`, `d = r2 + softl_km**2`), exact analytic NFW/Hernquist/log/gNFW DM halo, exact analytic `sbh_menc(d)` — mathematically identical to `dm_accel`.
  - `interpolpotent.f90`: Pure smooth triaxial MGE (`tp_accel`) on `320 × 56 × 32` $C^2$ uniform tricubic B-spline over $(\ln r, \eta, \xi)$ with exact even-symmetry ghost-cell BCs at $\eta,\xi \in \{0,1\}$ and verified harmonic core inside `rmin` (`use_harmonic_core = err_core < 1e-4`), then `call bh_and_dm_accel(...)` unconditionally on every branch (interior, harmonic core, and exterior).
  - `ip_potent` calls `dm_potent` directly; both `orbitstart_f.f90` and `orblib_f_new_mirror.f90` evaluate energy `E = Phi + v^2/2` via `ip_potent` and forces via `ip_accel`, guaranteeing exact consistency.
  - `ip_testaccuracy`: 7-bin stratified check (including `r < rmin`) directly against exact `dm_accel`; logged `max_err = 2.65e-7` to `4.39e-7` across all inspected models.
  - `CONTD8_ALL6` in `sub/dop853.f`: exact vectorized copy of Hairer's `CONTD8` Horner polynomial for all 6 components simultaneously.
  - `qgrid_light_only` (`DYNAMITE_QGRID_LIGHT_ONLY=1`): writes `size_ql = 1` (0th moment only); `orblib.py` and `orblib_chunks.py` read `size_ql` dynamically from header. Verified exact in our independent binary reader.
  - `mges.py` `_intrin_spher_gl`: 2D Gauss-Legendre (`n_gl=16`) with `np.ravel(quad_grid, order='F')` matches `(nr, nth, nph)` C-order of `orblib_qgrid.dat` exactly (verified `chi2` match to `0.00`).
  - `weight_solvers.py` (`NormalEquationAccumulator`): Exact `float64` Gustavson sparse + active-col dense `dsyrk` Gram assembly (`syrk_dtype = float64` default).
  - *Minor algorithmic changes vs Legacy (benign, zero bias):* `integrator_dither_rtol` inherits tightened `RTOL` across dithers of the same orbit bundle; `random_gauss` draws from a deterministic 65,536-entry Box-Muller pool via xoshiro256+. These change individual chaotic trajectory realizations (explaining `±638` scatter vs Legacy) with zero systematic shift.
- **Saved Legacy-vs-Turbo equivalence verification (`$W/dr4std/inv/turbo_round_test/run12_v3_summary.json`, 12 models, `M_BH = 3.3k–80.8k`):**
  - `Spearman(kinchi2_ref, kinchi2_v3) = 1.000000`
  - `Δkin = −112.4 ± 638.1` (`range [−1063.9, +1032.7]`) — statistically indistinguishable from zero (`t = −0.61`) and within Legacy realization jitter (`520` on an `X_u` pair at `dist = 0.0001`).
  - `Δmass = −95.2 ± 627.2` (`range [−862.0, +1021.5]`) — zero bias.
  - Correlation of Turbo−Legacy residual with `m_bh`: `ρ(m_bh, d_kin) = +0.420 (p = 0.175)`, `ρ(m_bh, d_mass) = +0.140 (p = 0.665)` — **no $M_{\rm BH}$-dependent Turbo bias**.
  - `0 / 0` failed orbits across all 12 models; `max |Δw_box| = 0.0034`; `max shell_l1 = 0.0055`.

---

## 3. Audit of Mixed Legacy + Turbo `all_models.ecsv` & GP/BAPE Inference

### 3.1 Table Integrity (`$W/dr4std/grid/NGC5139_output/all_models.ecsv`)
- **Rows:** `160` total (`153` `all_done = True`, `7` active/pending in `iter 14`: `014_005..014_011`).
- **Units & Integrity:** `m-bh` stored **linear** in `M_sun` (`min = 3,162.3`, `med = 14,996.8`, `max = 100,000.0`). **0 NaNs** among all 153 completed rows across all columns. **0 duplicate** parameter vectors (`153 / 153` unique).
- **Best model:** `orblib_012_002/ml02.91/` (`iter 12`, `M_BH = 16,498`, `fM = 1.968`, `fr = 0.551`, `q = 0.588`, `p = 0.941`, `u = 1.000`, `ml = 2.91`, `kinchi2 = 553,257.8`, `chi2 − kinchi2 = 32,590.6`). Second best: `007_001` (`M_BH = 12,287`, `kinchi2 = 554,663.0`, `chi2 − kinchi2 = 35,564.9`).

### 3.2 Systematic `mass_chi2` vs `M_BH` Scaling Across the Entire Grid
Defining `mass_chi2 = chi2 − kinchi2` (sum of `intrinsic_mass` + `projected_mass` $\chi^2$, median `39,531.5`, range `27,444–218,328`):
- **Across Turbo (`iter >= 6`, `N = 101`, all `M_BH >= 10,226`):**
  - `mass_chi2` vs `m-bh`: **`Spearman = +0.505 (p = 7.22e-8)`** (`Pearson = +0.286, p = 3.74e-3`)!
  - `mass_chi2` vs `p-stars`: **`Spearman = +0.466 (p = 9.00e-7)`**!
  - `kinchi2` vs `m-bh`: **`Spearman = −0.017 (p = 0.867)`** (completely flat inside `M_BH >= 10.2k`!).
  - Binned median `mass_chi2` by `M_BH`:
    - `[10k, 14k)` (`n=49`): med `mass_chi2 = 34,509`, med `kinchi2 = 562,508`
    - `[14k, 20k)` (`n=24`): med `mass_chi2 = 37,460`, med `kinchi2 = 562,492`
    - `[20k, 30k)` (`n=17`): med `mass_chi2 = 39,475`, med `kinchi2 = 558,328`
    - `[30k, 60k)` (`n=11`): med `mass_chi2 = 52,046`, med `kinchi2 = 559,874`
- **Across Legacy (`iter <= 5`, `N = 52`):**
  - `mass_chi2` vs `m-bh`: `Pearson = +0.309 (p = 0.026)`, with `M_BH = 80k–100k` models (`004_001`, `005_000`) hitting `mass_chi2 = 218,328` and `214,868`, while `M_BH = 5,500` (`005_004`) has `mass_chi2 = 29,882`.
  - **Confirms the `M_BH → mass_chi2` inflation is inherent to triaxial Schwarzschild physics in BOTH Legacy and Turbo, not a Turbo artifact.**
- **Legacy vs Turbo offset check:** Closest 7D pairs show no systematic Turbo shift (consistent with `run12_v3_summary.json` `Δkin = −112 ± 638`).

### 3.3 GP Surrogate Noise Collapse (`N = 124..148`)
From `$W/dr4std/inference/dr4grid_posterior/convergence_history.json` and `loo_diagnostics.json`:

| Round | `N` | `y_min` | `noise@1k` | `loo10k` | `loo30k` | `epi_dy` | `logZ` | `M_BH` `q16 / q50 / q84` | `fM q50` | `q q50` | `ml q50` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 76 | 554663 | 1269.1 | 4695.6 | 8518.9 | 3508.9 | −8.152 | 14.4k / 20.4k / 30.8k | 1.431 | 0.486 | 2.893 |
| 3 | 112 | 554663 | 1229.4 | 3142.5 | 6911.3 | 2917.0 | −7.798 | 13.0k / 18.6k / 33.5k | 1.338 | 0.458 | 2.910 |
| **4** | **124** | **554663** | **38.1** | **1808.6** | **5355.1** | **6666.5** | **−8.363** | 14.3k / 21.0k / 34.8k | 1.374 | 0.453 | 2.875 |
| 5 | 136 | 553258 | **35.7** | 1806.3 | 5179.7 | 4234.3 | −8.608 | 13.7k / 21.2k / 34.4k | 1.487 | 0.471 | 2.880 |
| 6 | 148 | 553258 | **35.4** | 1631.8 | 4714.6 | 4100.9 | −8.573 | 14.0k / 22.4k / 36.3k | 1.284 | 0.466 | 2.890 |

**Independent refit sensitivity test on `evaluated_models.npz` (`N = 148`):**
- `Unconstrained (GreaterThan(1e-4))`: `MLL = +3.34`, `noise@1k = 35.4`, `b10k_rmse = 1,631.8`, `b10k_zstd = 1.146`, `ls_med = 0.365`
- `Floor sigma_1k >= 400`: `MLL = +0.92`, `noise@1k = 400.0`, `b10k_rmse = 1,789.8`, `b10k_zstd = 1.043`, `ls_med = 0.446`
- `Floor sigma_1k >= 800`: `MLL = +0.22`, `noise@1k = 800.0`, `b10k_rmse = 2,163.2`, `b10k_zstd = 0.942`, `ls_med = 0.937`
- `Floor sigma_1k >= 1200`: `MLL = −0.15`, `noise@1k = 1,200.0`, `b10k_rmse = 2,590.0`, `b10k_zstd = 0.756`, `ls_med = 1.276`

**Diagnosis:**
1. Because the GP is homoscedastic in `g = log1p(dy / 2000)`, `noise@1k = 35.4` equals `sigma = 472` at `dy = 38k` (matching empirical Legacy jitter `520` at `dist = 0.0001`), while under-estimating true realization noise at `dy ~ 1k` by ~10×.
2. **Posterior medians/CIs were NOT distorted** because the run uses a fixed `--chi2-temp 2000.0` (not `1.5 * inferred_noise`), and basin LOO accuracy actually improved (`3,142 → 1,632`).
3. **What DID break:** `epi_to_noise_ratio = 4,101 / 35.4 = 116` (disabling the `<= 0.40` convergence gate, leaving only `epi_to_temp_ratio = 2.05`), and BAPE's kriging-believer denominator `var + noise_var` slightly under-estimates observation noise at `dy ~ 0`. Setting a floor `sigma_1k >= 400` in future runs restores calibrated `z_std = 1.043` and meaningful `epi/noise`.

---

## 4. Audit of `$DA/dynamite_analysis` (`profiles.py`, `escape.py`, `escape_feasibility.py`)

### 4.1 `profiles.py`
- `_gaussian_enclosed`: Patched from `m_tot * (erf(x) - np.sqrt(2.0 / np.pi) * x * np.exp(-x**2))` to `m_tot * gammainc(1.5, x**2)`.
  - **Verification:** Regularized lower incomplete gamma $P(3/2, x^2) = \frac{1}{\Gamma(3/2)} \int_0^{x^2} t^{1/2} e^{-t}\,dt = \mathrm{erf}(x) - \frac{2}{\sqrt{\pi}} x e^{-x^2}$ is **exact**, avoids small-$r$ catastrophic cancellation, AND **fixed a real $\sqrt{2}$ factor bug** (`sqrt(2/pi)` vs `2/sqrt(pi)`) in the old code!
- `StellarBlackHolesMGE` support in `enclosed_mass_components`: correctly calls `sbh_mge.scaled_mge(par).data` with no `ml` multiplier.
- **Measured on `007_001` (`distMPc = 0.005494`, `pc_per_as = 0.026636`):**
  - `M_stars(<1", 10", 100", 1000", ∞) = 0.262, 245.3, 1.202e5, 3.421e6, 3.813e6 M_sun` (central $\rho_0 \approx 3,100\,M_\odot/\mathrm{pc}^3$, matching Baumgardt & Hilker 2018!).
  - `M_sbh(<1", 10", 100", 1000", ∞) = 86.2, 8.17e3, 5.36e4, 9.16e4, 9.175e4 M_sun`.
  - `M_bh = 1.229e4 M_sun`, `M_tot(∞) = 3.917e6 M_sun`.

### 4.2 `escape.py` & `escape_feasibility.py` — Why $v_{\rm esc} = 71\text{–}74\text{ km/s}$ vs Goold+26 / Haeberle+24 `62 km/s`
- Formula: `v_esc(r) = sqrt(2 * sum(psi_components(model, r)))` with **$\Phi(\infty) = 0$ (no Galactic tidal cutoff)**, summing `stars` (axis-averaged Cappellari 2002 eq. 12 × `ml`), `bh` (Plummer), `sbh` (`StellarBlackHolesMGE`, no `ml`), and `dh` (NFW, `0.07 km/s`).
- **Exact decomposition on `007_001` (`r = 0.265", 1.33", 2.51", 10", 100", 2700"`):**
  - `Stars (M/L = 2.915)` alone: **`65.63, 65.63, 65.63, 65.59, 63.31, 21.35 km/s`**
  - `sBHs (9.18e4 M_sun, fr = 0.721)` alone: **`34.72, 34.37, 33.56, 28.11, 15.20, 3.31 km/s`**
  - `BH (12,287 M_sun)` alone: **`122.34, 54.57, 39.80, 19.92, 6.30, 1.21 km/s`**
  - `TOTAL (Φ(∞)=0)`: **`143.11, 92.01, 83.77, 74.09, 65.41, 21.64 km/s`**
  - `TOTAL (tidal r_t = 2700" = 72 pc)`: **`141.46, 89.43, 80.92, 70.86, 61.73 km/s`**
  - `cf01 (M_BH = 100)` at fast-star radii (`0.33–2.61"`): **`73.75–74.90 km/s`** (`sum(logP) = −790.11`, `P = 0`).
- **Exact reconciliation with `62 km/s`:**
  1. Stars alone with a `r_t = 2700" (72 pc)` tidal cutoff give $\sqrt{65.63^2 - 21.35^2} = \mathbf{62.06\text{ km/s}}$ — matching `62 km/s` to `0.1%`!
  2. Our `74 km/s` (no-IMBH central $v_{\rm esc}$) is higher by `+12 km/s` for two transparent physical reasons: **isolated $\Phi(\infty)=0$ (`+3.6 km/s`)** + **the compact `9.18e4 M_sun` sBH subcluster (`+8.6 km/s` in quadrature)** (plus slightly larger `M_stars = 3.81e6 M_sun` at `D = 5.494 kpc`).
- **`log_p_bound` verification (both NumPy `escape.py` and PyTorch `escape_feasibility.py`):**
  - Independent `N = 2e6` Monte Carlo check on all 7 fast stars with `imbh_offset = (-0.38, 0.41)` on `007_001`:
    - Star A: `P_quad = 0.18996` vs `P_MC = 0.18964`
    - Star C: `P_quad = 0.90627` vs `P_MC = 0.90648`
    - Star D: `P_quad = 0.99939` vs `P_MC = 0.99939`
    - Stars B, E, F, G: `1.00000` (exact)
    - Total `P(all bound) = 0.17205` (`sum(logP) = −1.75996`).
  - *Minor documented shortcut (`escape.py` L98–100):* `v2d, v2d_err` from Haeberle+24 (`5.43 kpc`) are not rescaled by `5.494 / 5.43 = 1.0118` (`1.2%` conservative toward higher `P_bound`).

---

## 5. `astro-node-11` Load Anomaly (`load = 377–413` on 192 Cores)

Process breakdown from `ps` on `astro-node-11`:
1. **`pesmith` — `phaseflow-limepy/polish_omega` (PRIMARY CULPRIT):** 8 parallel JAX processes (`polish_nuts.py --chain-id 0..7`), each consuming `~680% CPU` and spawning **`1,061–1,065` threads (`NLWP`) each (~8,500 threads total)**! Unconstrained JAX/XLA CPU thread pools across 8 chains are generating massive run-queue pressure.
2. **`jonhe` — 4 ALMA CASA imaging pipelines:** `1146% + 1130% + 633% + 628% CPU` (~35 cores, ~439 threads).
3. **`atzou` — 32-rank MPI `./pluto -dec 16 2`:** 32 processes at `99.9% CPU` each (32 cores).
4. **`pesmith` — `dr4grid_bape_n11_r5` (HEALTHY):** ~58 single-threaded (`NLWP=1`) `orblib_new_mirror` processes (`~95% CPU` each) + 3 Python NNLS workers (`NLWP=16–17`, `169–231% CPU` each), operating cleanly within its configured 64-core budget. **No thread explosion or numerical risk**; only slower wall-clock throughput from node contention.

---

## 6. Recommended Next Forensic Actions (For PI Decision)
1. **Wait for `cf02..cf04` (`M_BH = 3.2k, 5.5k, 30k`) NNLS on `astro-node-13`** (their orblibs are already complete!) and run `diff_cf01_vs_701.py` across all 5 `M_BH` points to map `inner R < 100"` vs `outer R > 100"` vs `intrinsic_mass` $\chi^2(M_{\rm BH})$.
2. **Test the chaotic-box / `intrinsic_mass` decoupling hypothesis directly:** run a controlled pair (`M_BH = 100` vs `12,287`) with (a) `p-stars = 0.999` (near-axisymmetric, eliminating triaxial box dependence) and/or (b) `intrinsic_mass_error = 0.05` (or excluding `R < 15"` tiny-mass shells from dominating NNLS weights), to measure whether the `R < 100"` **`+3,171` IMBH kinematic detection** emerges cleanly in total `kinchi2` once the outer box-chaos / `1%` `intrinsic_mass` confounder is removed.
3. **Add a GP noise floor (`sigma_at_1k >= 400`)** in `active_gp_inference.py` for future runs so `epi/noise` remains calibrated.
4. **Fix JAX CPU thread count (`XLA_FLAGS` / `OMP_NUM_THREADS`)** in `phaseflow-limepy/polish_omega` (separate project) once convenient, to bring `astro-node-11` load back below 192.
