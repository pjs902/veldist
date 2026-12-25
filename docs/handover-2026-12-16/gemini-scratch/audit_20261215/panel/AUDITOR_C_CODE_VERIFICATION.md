# Independent Auditor C — Numerical Software, Fortran Integrator, & NNLS Verification Report

**Auditor Role:** Independent Auditor C (Numerical Software, Fortran Integrator, & NNLS Verification Engineer)  
**Audit Mode:** Strictly read-only inspection of live cluster code (`astro-node-11`, `W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat`), raw Fortran/C/Python diffs, raw orbit-library & NNLS logs, saved benchmark JSONs/ECSVs, and local analysis scripts.  
**Core Question Audited:** *"Are we really, really sure our integration and NNLS changes are totally safe and science ready?"*

---

## Executive Verdict

**`dynamite-turbo v3` (HEAD `e7596e8` on `feature/turbo-round`) is SAFE FOR PAPER 1** for both orbit integration (`interpolpotent.f90`, `dmpotent.f90`, `orblib_f_new_mirror.f90`, `dop853.f`) and exact-`float64` NNLS weight solving (`weight_solvers.py`, `_fast_orblib.c`, `mges.py`, `orblib_chunks.py`). Every single numerical kernel in the production `v3` pipeline was audited equation-by-equation against the underlying mathematics and against unmodified Legacy DYNAMITE (`fcecd2f`):

- **Potential & Integrator (`v3`):** Mathematically exact $C^2$ tricubic B-spline for the smooth cored MGE + machine-precision analytic Plummer BH / DM / sBH (`max_err = 3.01e-7` to `4.39e-7`, **565×–896× more accurate** than Legacy's `1.70e-4`–`3.56e-4` trilinear table). Exact `a = +grad(Psi) = -grad(Phi)` consistency with `dm_potent` and `start_grid.py`. Zero failed orbits across `540,000` bundles in `run12_v3_clean`, `37.9×` fewer DOP853 retries, zero systematic bias vs Legacy (`Δkin = -112.4 ± 610.9`, Spearman `ρ = 1.000000`).
- **The `1.07–2.37B rmin_hits` Alarm is 100% a Logging Artifact, NOT a Numerical Bug:** Legacy `orblib_f_new_mirror.f90` never called `ip_stop()` (so Legacy *never printed* `count_Rmin`), and `audit_iter6_turbo_models.py` grepped a v3-only string (`"Number of times inside rmin:"`), forcing Legacy to report `0`. Physically, `rmin = 3.1623e-3"` is **identical** in Legacy and Turbo v3 (`3.16×` smaller than the BH Plummer softening `a = 0.01"`), and box orbits naturally spend `~1.55–1.71%` of their `53–70B` force evaluations passing through `r <= rmin`, where Turbo v3 achieves `9e-16`–`2.35e-7` accuracy (eliminating Legacy's `5.5e-5` boundary jump across `r = rmin`).
- **`cf01_mbh_100` vs `007_001` (`-9,182 mass_chi2`, `-5,480 kinchi2`) Cannot Be Caused by a `v3` Fortran Bug:** It is real triaxial box-orbit scattering by the central `12,287 M_sun` Plummer point mass (`129×` fewer box retries and `10×` lower `orbclass` chaos metric at `M_BH = 100`, with a spatially coherent `+3,171` *worse* core HST PM at `R < 100"` vs `-8,037` *better* outer HST+Gaia PM). One optional Legacy re-run of `cf01` is specified below if the PI wants airtight referee proof.
- **Exact-`float64` NNLS (`v3`):** Mathematically bit-equivalent (`Δχ² = -1.61e-6`, `Δkinchi2 = +1.09e-6`, rel `2e-12` on identical Round-1 Legacy `orblib_001_001` archives; KKT strong-convexity duality gap `1.6e-10`–`5.7e-8`). **Caveat:** the `Δχ² = +0.0013` `m06_legacy_rep1` cross-check claimed in `TURBO_NOTES.md` has no saved log file on disk (though the much tighter `1.6e-6` parity on `orblib_001_001` IS saved on disk).
- **Important Hidden Discovery (Pre-existing DYNAMITE Sensitivity, NOT a `v3` Bug):** Forensic inspection of the `m06` ablation logs revealed that changing ONLY `random_seed` (`4242 → 4243`) on **bit-identical orbit trajectories** (`m06_v3` vs `m06_seed_only`, identical `DOP853_STATS` down to the single call!) shifts `kinchi2` by `+1,867.6` and `mass_chi2` by `+1,022.3` on extreme low-`q` (`0.238`) models via `XOUT = step*(1+ran1(1))` phase sampling interacting with unfloored empty 3D `qgrid` cells.
- **Diagnostic Scripts & `turbo_v4` Have Real Bugs / Stale Outputs (CONDITIONAL / BLOCK):**
  - `gaia_anisotropy_feasibility.py` patch is **verified bug-free** (`+14.3°` sign empirically confirmed to zero `med(vR)` on both HST and Gaia), **but `gaia_aniso_results.json` and `gaia_anisotropy_diagnosis.png` on disk are STALE pre-patch artifacts (Dec 14 17:00)**!
  - **`run_kamann_ml_proto.py` has an active `-985.3` hardcode bug** (line 230 subtracts old pre-patch `555648.3` from patched `ev['kinchi2']`) AND overwrites `orbit_weights.ecsv` with `w_gaia=10` weights (line 184).
  - **`audit_iter6_deep_observables.py`** still has unpatched contiguous tube slicing (reporting `tube_pos = 0.022%`, `tube_neg = 98.04%`!) and unpatched `pm_chi2` leakage (`+544` to `+1011`).
  - **`diff_cf01_vs_701.py`** still leaks per-set `pm_chi2` into `set0/..set4/` and **silently drops 16 outer HST apertures (`R = 320"–372.5"`, `7,412` chi2)** from its radial ring table.
  - **`turbo_v4` Tier 1B (`DPRKN8`) is BLOCKED for `v4`:** `e2e_dprkn8_summary.json` contains an unreported **`Δmass_chi2 = +6,814.2` (`Δchi2_tot = +7,079.5`)** jump omitted from `TIER1_TIER3_V4_ROADMAP.md`, and was only tested at `dithering=1` on a single model.

---

## 1. Audit of `dynamite-turbo v3` Fortran Integrator (`e7596e8` vs Legacy `fcecd2f`)

### 1.1 Equation-by-Equation Verification of `legacy_fortran/interpolpotent.f90`

1. **Uniform Tricubic B-Spline Basis & Prefilter (`solve_tridiag_bspline`, `prefilter_3d`, lines 83–160, 359–385):**
   - Basis weights on $t \in [0, 1]$:
     $$w_0(t)=\tfrac{1}{6}(1-t)^3,\quad w_1(t)=\tfrac{1}{6}(3t^3-6t^2+4),\quad w_2(t)=\tfrac{1}{6}(-3t^3+3t^2+3t+1),\quad w_3(t)=\tfrac{1}{6}t^3$$
     Verified exact partition of unity ($\sum w_k = 1$), exact $C^2$ continuity across all knots, and exact node evaluation $S(i) = \frac{1}{6}(c_{i-1} + 4c_i + c_{i+1}) = f_i$.
   - **Radial boundary (`bc_mode = 0`, lines 99–101, 117–119):** Enforces natural BC $S'' = c_0 - 2c_1 + c_2 = 0 \Rightarrow c_0 = 2c_1 - c_2$ and $c_1 = f_1$ (and symmetrically at $i=n$). Exact.
   - **Angular boundaries (`bc_mode = 1`, lines 102–105, 120–123):** Enforces zero first derivative $S' = (c_2 - c_0)/2 = 0 \Rightarrow c_0 = c_2$ and $\frac{4}{6}c_1 + \frac{2}{6}c_2 = f_1$ (and symmetrically at $i=n$) in $\eta = |z|/(|z|+\rho)$ and $\xi = |y|/(|x|+|y|)$.
     - *Mathematical proof of even symmetry:* For any triaxial MGE $\rho(x^2, y^2, z^2)$, $-a_x/x$, $-a_y/y$, $-a_z/z$ are smooth functions of $(x^2, y^2, z^2)$. At fixed $r$:
       - $\eta \to 0 \implies z = r\eta + O(\eta^2) \implies z^2 = O(\eta^2) \implies \partial_\eta|_{\eta=0} = 0$.
       - $\eta \to 1$ ($\delta = 1-\eta \to 0$) $\implies \rho = r\delta + O(\delta^2) \implies x^2, y^2 = O(\delta^2) \implies \partial_\eta|_{\eta=1} = 0$.
       - Identically for $\xi \to 0$ ($y^2 = O(\xi^2)$) and $\xi \to 1$ ($x^2 = O((1-\xi)^2)$).
     - The `tinyval = 1.0e-6_dp` grid-edge offset (lines 235–247) introduces only $O(\text{tinyval}^2) \sim 10^{-12}$ perturbation while avoiding `0/0` in `-vx/x`.
   - **Index bounds & sign symmetry (`ip_accel`, lines 336–390):**
     - `u_r = (0.5_dp * log(r2) - lnrminp) * inv_lnrstep` equals $(\log_{10} r - r_{\log\min}) / \Delta\log_{10} r$ exactly.
     - Clamping `ir = min(max(int(u_r)+1, 1), nRadius-1)` accesses `ir-1 .. ir+2` strictly inside allocated `0:nRadius+1` (likewise for `ie, ix`).
     - Scaling `sc = rc3 + r^3` (`rc3 = minval(sigobs_km)**3`) removes the $r^{-3}$ asymptotic decay of $-a_i/x_i$, leaving an $O(1)$ smooth function across 7 decades in $r$.
     - Negative octants: `eta, xi` use `abs(x), abs(y), abs(z)`, so `sx, sy, sz > 0` are even in $(x,y,z)$, and `vx = -x * sx / (rc3 + r^3)` has the exact odd-in-$x$, even-in-$(y,z)$ triaxial symmetry.
   - **Measured force accuracy (`$W/dr4std/inv/fix_interp/prof_v3_m00.txt`, `prof_v3_m10.txt` vs `prof_leg_m00.txt`, `prof_leg_m10.txt`, 32,000 points over $3\times10^{-4}\text{–}5\times10^3"$):**
     - `m00 (q=0.535)`: Turbo v3 max rel error **`3.01e-7`** vs Legacy **`1.70e-4`** (**565×** better).
     - `m10 (q=0.205)`: Turbo v3 max rel error **`3.97e-7`** vs Legacy **`3.56e-4`** (**896×** better).
     - Across the critical `r = rmin = 3.1623e-3"` boundary (`m00`):
       - Legacy jumps from `0.0000e+00` (`r=1.94e-3"`) to **`5.48e-5`** (`r=3.25e-3"`) and **`1.09e-4`** (`r=9.17e-3"`, right at the BH softening radius `a=0.01"`).
       - Turbo v3 is **`9.35e-16`** (`r=1.94e-3"`), **`6.47e-16`** (`r=3.25e-3"`), and **`5.12e-16`** (`r=9.17e-3"`) — **zero boundary discontinuity**.

2. **Inner Harmonic Core (`r2 <= rmin2`, lines 172–205, 391–396):**
   - Samples pure MGE (`tp_accel`, excluding BH/DM) at `r_probe = 0.7*rmin/sqrt(3)` (`r = 0.7*rmin = 0.00221"`), setting `core_ax = -vx/r_probe`, etc., and self-verifies at `r = rmin` along 4 directions (`x, y, z, (1,1,1)/sqrt(3)`) against `tp_accel` (`use_harmonic_core = err_core < 1e-4`).
   - Because $\omega$ Cen's smallest MGE Gaussian has $\sigma_{\min} = 2.00"$ (stars) / $2.48"$ (sBH), $(r_{\min}/\sigma_{\min})^2 \approx 2.5\times10^{-6}$, giving measured pure-MGE harmonic error **`2.35e-7`** on `007_001` & `cf01` and **`1.16e-6`** on `006_007` — safely $100\times$–$400\times$ below the `1e-4` gate (and falls back automatically to exact `tp_accel` if a future model has a sub-milliarcsec cusp).
   - Outside `r >= rmax` (`15,043"`), falls back to exact `tp_accel` + `bh_and_dm_accel`.

3. **Potential–Force Consistency (`a = +grad Psi = -grad Phi`) Across `dmpotent.f90`, `interpolpotent.f90`, `orbitstart.f90`, and `start_grid.py`:**
   - Verified line-by-line in `dmpotent.f90` (`dm_potent` lines 525–593 vs `dm_accel` lines 596–660 vs `bh_and_dm_accel` lines 710–778):
     - **Plummer BH:** $\Psi_{\rm BH} = \frac{G M_{\rm BH}}{\sqrt{r^2 + a^2}} \implies a_i = \partial_i \Psi_{\rm BH} = -\frac{G M_{\rm BH} x_i}{(r^2+a^2)^{3/2}}$. `bh_and_dm_accel` (`d = r2 + softl_km**2; t = -grav_const_km*xmbh/(d*sqrt(d))`) matches `dm_accel` and `dm_potent` identically.
     - **NFW (`case 1`), Hernquist (`case 2`), Cored Log (`case 3`), gNFW (`case 5`), Zhao sBH (`sbh_present`):** Every branch in `bh_and_dm_accel` is algebraically identical to `dm_accel` and the exact gradient of `dm_potent`.
     - **Note on NFW `dnorm << 1`:** Both Legacy `dm_accel` and Turbo `bh_and_dm_accel` evaluate `log(1+u) - u/(1+u)` (using `2*atanh(u/(2+u))` for `u<1`), which loses ~7 digits at $u = r/r_c \sim 10^{-7}$. Harmless for $\omega$ Cen (`f_dh = 1e-6`, NFW is $\sim 10^{-12}$ of total force) and unchanged from Legacy.
   - **IC consistency (`orbitstart.f90` & `start_grid.py`):** `ip_potent` still delegates directly to exact `dm_potent`. Production uses `initial_conditions: actions` (`start_grid.py`), which parses `infil/parameters_pot.in`, constructs the exact triaxial MGE + Plummer BH (`scaleRadius = soft_arcsec * arcsec_pc`) in AGAMA, cross-checks stellar acceleration against DYNAMITE's `TriaxialVisibleComponent` (`check_stars`, `tol=1e-3`), and verifies box equipotentials to `rtol=1e-9`.

4. **Audit of `legacy_fortran/orblib_f_new_mirror.f90` & `sub/dop853.f`:**
   - `CONTD8_ALL6` (`dop853.f:879–891`): Identical Horner polynomial to 6 scalar calls to `CONTD8`.
   - `project` (`orblib_f_new_mirror.f90:1130–1163`): Algebraically identical fused matrix-vector multiply combining `(theta, phi, psi_proj)` and `psgn/vsgn`.
   - `psf_needs_conv` (`psf_sigma(1, pf) > 1.0_dp`): Verified `psf_sigma` is already converted from arcsec to **km** at line 1323 (`conversion_factor = 8.219e11 km/arcsec`), matching Legacy line 1347 identically. On $\omega$ Cen `orblib.in`, only PSF 3 (LVM, `1.0" = 8.22e11 km`) triggers convolution; MUSE, HST PM, Gaia PM, RVS all have `sigma = 0.0`.
   - `aperture_boxed_overlaps`: Uses `pad = 7.0 * psf_sigma` (tail probability $2.6\times 10^{-12}$); when an orbit misses an aperture, `histogram_add_n_stored` still increments `h_n_stored(ap)` so normalization is bit-identical.
   - `histogram_boxed_store_fused`: Boundary test `if (x <= 0.0_dp .or. x >= b1) cycle` is the exact logical negation of Legacy `if (x > 0.0_dp .and. x < b1)`. Direct-to-bin accumulation into velocity-contiguous `(nvel, nap)` / `(nv1, nv2, nap)` arrays produces identical sparse Fortran records.
   - `qgrid_store` (`Omega == 0.0_dp` fast path, lines 748–819): Checked all 8 entries of `jlut(ix, iy, iz)` against `psgn1` (lines 1087–1090) — **1-to-1 exact match**, including the Legacy `py == 0.0_dp` edge case (`y >= 0` matches both `iy=0,1`, adding `+2.0_dp` in `qgrid_light_only` and looping `iy=0,1` otherwise).
   - `qgrid_light_only` (`DYNAMITE_QGRID_LIGHT_ONLY=1`, `size_ql=1`): Reduces `qgrid` files 16× without touching density moment 0; guarded in `orblib.py:2681` to raise `ValueError` if `return_intrinsic_moments=True` is ever requested.
   - `dither_rtol` inheritance (lines 427, 580–582, 682): Resets `integrator_dither_rtol = integrator_accuracy` (`1e-5`) at the start of every orbit bundle (`dith == 0`), and only *tightens* (`min`) within the 27 dithers of that bundle. Verified in `m06_nodither` (`logs/m06_nodither.log`): `kinchi2 = 667,587.5` vs `m06_v3 = 667,635.5` (`Δkin = +48.0`, 27× below Legacy MC jitter).
   - `random_gauss` (`65,536`-entry Box-Muller pool + `xoshiro256+`, lines 105–146): Used *only* for LVM PSF convolution (`1.0"` PSF on `32"` spaxels); mean/variance error of a 65k normal pool is `<0.004"`.

### 1.2 Forensic Explanation of the `1.07–2.37 Billion rmin_hits` (Turbo v3) vs `0` (Legacy)

Exact log extraction across all chunks (`$W/dr4std/grid/NGC5139_output/models/...` and `counterfactuals/batch_d5494/...`):

| Model | Code | Tube `rmin_hits` | Box `rmin_hits` | Total `rmin_hits` | Box Total `nfcn` | Box `rmin` % of `nfcn` | Box Retries |
|---|---|---:|---:|---:|---:|---:|---:|
| `005_004` (iter 5) | **Legacy** | **not printed** (`0` reported) | **not printed** (`0` reported) | **not printed** | N/A | N/A | `350,802` |
| `006_007` (iter 6) | Turbo v3 | `37,604,797` | `1,185,209,947` | `1,222,814,744` | `78.57B` | `1.51%` | `15,973` |
| `007_001` (`M_BH=12.3k`) | Turbo v3 | `33,933,232` | `1,086,445,264` | `1,120,378,496` | `70.11B` | `1.55%` | `12,035` |
| `cf01` (`M_BH=100`) | Turbo v3 | `23,706,809` | `910,209,129` | `933,915,938` | `53.20B` | `1.71%` | `93` |

Three exact facts completely explain the `1.07–2.37B` vs `0` discrepancy:
1. **Legacy Never Printed `count_Rmin` (`git grep ip_stop fcecd2f`):** In Legacy `fcecd2f`, `ip_stop()` was ONLY called in `orbitstart.f90` and `orbitstart_bar.f90` — **NEVER in `orblib_f_new_mirror.f90`**. Turbo v3 added `call ip_stop()` to `integrator_stop()` (`orblib_f_new_mirror.f90:379`) and widened `count_Rmin` from 32-bit `i4b` (which would silently overflow at `2.147B`!) to 64-bit `integer(kind=8)`. Furthermore, Legacy `ip_stop` printed `"Number of times the points where inside the interpolation:"`, whereas `audit_iter6_turbo_models.py:91` greps `"Number of times inside rmin:"`.
2. **Physical Centrophilic Box-Orbit Pericenters:** Both Legacy and Turbo v3 define the exact same inner grid radius `rmin = min(minval(sigobs)/10, 10**rlogmin * 0.01) = 3.1623e-3"` (`0.00316"`), which is **`3.16×` smaller than the Plummer BH softening `a = 0.01"`**. Box orbits ($L \approx 0$) plunge through `r <= 0.00316"` twice per radial period over 200 periods while DOP853 takes dense adaptive steps near pericenter — naturally accounting for `~1.5–1.7%` of all `53–79B` box force evaluations.
3. **Minor Cosmetic Counter Artifact (`+400` per chunk):** In `ip_setup()`, `ip_testaccuracy()` runs 400 test points inside `rmin` (bin 0) *after* `ip_read()` without zeroing `count_Rmin` afterward, which is why outer chunks 11–16 (which never reach `rmin`) all print `Number of times inside rmin: 400`. Zero scientific impact.

### 1.3 Could Any Fortran Change in `v3` Cause or Amplify `cf01_mbh_100` vs `007_001` (`-9,182 mass_chi2`, `-5,480 kinchi2`)?

**NO.** Four independent lines of direct evidence rule out a `v3` integrator artifact:
1. **Force Accuracy at Both `M_BH` Values:** `ip_testaccuracy` explicitly verified `max_err = 3.279e-7` (`007_001`) and `4.386e-7` (`cf01`), with identical pure-MGE harmonic core error `2.35e-7` and machine-precision analytic Plummer BH force in both models.
2. **No `M_BH`-Dependent Bias in `run12_v3_clean` (`$W/dr4std/inv/turbo_round_test/run12_v3_summary.json`):** Across 12 production models spanning `M_BH = 3,329` to `80,785 M_sun`, Turbo v3 vs Legacy gives `Δkin = -112.4 ± 610.9` (`-0.017%`), `Δmass = -90.4 ± 584.9`, Spearman `ρ = 1.000000`, `max |Δw_box| = 0.34%`, `shell_L1 <= 0.0055`. Splitting by `M_BH < 20k` (5 models, mean `Δmass = -389`) vs `M_BH > 20k` (7 models, mean `Δmass = +115`) shows only `~500` (~0.8σ), **18× smaller** than `cf01`'s `-9,182`.
3. **Direct Physical Mechanism in Orbit Diagnostics (`orbclass`, retries, active support):**
   - `007_001` (`M_BH = 12,287`): `box retries = 12,035`, `box nfcn = 70.1B`, `orblibbox.dat_orbclass.out` col-5 mean = `2536.5`, `n_nonzero = 15,032`, `w_box = 5.12%`.
   - `cf01` (`M_BH = 100`): `box retries = 93` (**129× fewer**), `box nfcn = 53.2B`, `orblibbox.dat_orbclass.out` col-5 mean = `261.1` (**10× lower**), `n_nonzero = 18,353` (**+3,321 more active orbits**), `w_box = 6.32%`.
   - Crucially, `diff_cf01_vs_701.json` shows a **spatially coherent radial sign flip** in HST PM: `cf01` is **`+3,171` WORSE** inside `R < 100"` (`+96.6/bin` at `R < 15"`!) and **`-5,776` BETTER** at `R = 100–320"` plus **`-2,261` BETTER** in Gaia PM (`R > 350"`). This is classic triaxial box-orbit scattering by a central point mass (Gerhard & Binney 1985; Merritt & Valluri 1996).
4. **Pre-existing Empty-Cell Realisation Noise (Discovered in `m06` Ablations — Important for GP Noise Floor!):**
   - On extreme low-`q` model `m06` (`orblib_002_002`, `q = 0.238`, `M_BH = 35.6k`, `mass_chi2 ≈ 98k`):
     - `m06_v3` (`seed=4242, ml=0`): `kinchi2 = 667,635.5`, `mass = 97,838.1`
     - `m06_seed_only` (`seed=4243, ml=0`): `kinchi2 = 669,503.1` (**`+1,867.6`**), `mass = 98,860.4` (**`+1,022.3`**) — despite **100% identical `DOP853_STATS` down to the single call**, identical `mass_qgrid.ecsv`, and identical `parameters_pot.in`!
     - `m06_ml_only` (`seed=4242, ml=+1e-6`): `kinchi2 = 671,626.1` (`+3,990.6`), `m06_replica` (`4243, +1e-6`): `672,973.5` (`+5,338.0`), `m06_rep2` (`4244, -1e-6`): `675,356.7` (`+7,721.2`), vs unmodified Legacy `m06_legacy_rep1` (`4243, +1e-6`): `667,397.1` (`-1,302.3` vs Legacy `dr4grid`).
   - **Root cause:** `orblib_f_new_mirror.f90:841` sets each dither's sampling phase via `XOUT = X + step*(1 + ran1(1))`. Shifting the 50,000-point phase shifts discrete photons into/out of ultra-low-mass 3D `qgrid` edge cells (`lum_intr_rel_err = 0.01` with zero floor, `e_i ~ 10^-11`), coupling into `mass_chi2` and `kinchi2`. This is intrinsic to DYNAMITE's unfloored `qgrid` objective (already proved in `tier3b_eim_summary.json`), NOT a `v3` bug, and does NOT explain `cf01`'s coherent core-vs-outer radial sign flip (`-9,182` `mass_chi2` at `q=0.472`).

---

## 2. Audit of `dynamite-turbo v3` Exact-`float64` NNLS & I/O (`weight_solvers.py`, `_fast_orblib.c`, `mges.py`)

### 2.1 Code & Mathematical Verification

- **Row Packing & `econ` Scaling (`weight_solvers.py:_feed_kin_chunks`, `_fast_orblib.c:pack_kin_block_and_nnz_f32_c/f64_c`):**
  - `use_c_pack` explicitly requires `not np.any(econ_kin_i == 0)`; any zero-error row falls back to Python `_econ_divide_block`, preserving the zero-error guard.
  - C kernel tiles `(64 × 64)` over `(orbit, row)`, computes `out_C[i*n_orbs + o] = (double)srow[i] * (1.0 / econ[i])` **strictly before** accumulation, and counts `row_nnz[i]` via thread-local buffers + critical reduction. Race-free, exact to $\le 0.5$ ULP.
- **Hybrid Sparse/Dense Gram Accumulation (`NormalEquationAccumulator.add`, `_fast_orblib.c:sparse_ata_upper_rows_f64_c`, `active_cols_rows_f64_c`, `scatter_add_upper_f64`):**
  - Exact partition of every row: `rnnz == 0` (skipped), `0 < rnnz <= sp_thresh` (`sparse_ata_upper_rows_f64_c`), `rnnz > sp_thresh` (BLAS `dsyrk` on active columns `< 0.60*n_g` + `scatter_add_upper_f64`, or full `dsyrk`).
  - `sparse_ata_upper_rows_f64_c` builds CSR with strictly ascending `csr_idx`, transposes to CSC, and parallelizes over disjoint columns `j` of column-major `G` (`if (i > j) break;` guarantees upper-triangle-only writes with zero data races).
  - `active_cols_rows_f64_c` emits strictly ascending `nz_cols_out`, so `scatter_add_upper_f64` writes `G[idx[i], idx[j]]` for `i <= j` strictly in the upper triangle with disjoint column ownership per thread.
  - Production `config_turbo_v3.yaml` sets `gram_syrk_dtype: float64` and `admm_precision: float64`. (Note: `admm_precision='float32'` + `admm_free_p=True` raises a clean `ValueError` as seen in `nnls_hybrid_n13.log`; harmless in `float64` mode.)
- **OpenMP Blocked Cholesky Solve (`potrs_lower_f64_omp`, `_fast_orblib.c:391–442`):**
  - Verified forward solve `L y = b` (`NB = 256` diagonal block + OpenMP row-strip updates `i_start..n`) and backward solve `L^T x = y` (OpenMP column-dot reductions `j in [j0, j1)` + diagonal back-substitution) on F-order lower-triangular `L`. Algebraically exact and race-free.
- **`row0` Total Mass & `chi2_by_tag` Accounting (`weight_solvers.py:2320–2595, 4889–4935`):**
  - Row 0 is excluded from `G` and enforced directly as ADMM linear equality `eq_coeff @ x = total_mass` (`row0_resid^2 ~ 1e-15` across all models).
  - **Crucial `chi2_by_tag` convention (source of diagnostic script bugs!):** In `construct_gram_and_rhs_blockwise`, `acc.tag = f"set{si}/"` is set **before** projected-mass rows for set `si` are added to `acc`. Therefore, `chi2_by_tag["set0/"]..["set4/"]` **INCLUDE** each dataset's projected-mass $\chi^2$. In `NNLS.solve()` (lines 4898–4901), `chi2_mass = ||A_mass @ w - b_mass||^2` (which includes *both* intrinsic and projected mass) is subtracted from `chi2_rest` to produce the **exact** `chi2_kin` saved to `all_models.ecsv`. Thus `NNLS.solve()` itself is **100% exact**; only diagnostic scripts that sum `chi2_by_tag["set*"]` without subtracting `pm_chi2` get fooled!
- **16 MB Sequential GPFS Streaming I/O (`_fast_orblib.c:700–928`):**
  - `walk_pm_records_fd_c` and `walk_losvd_records_fd_c` properly handle record headers spanning 16 MB chunk boundaries (`need = 28` / `20`, `memmove` tail + refill loop) and emit identical `int32`-word offsets `start[k] = (p_bytes >> 2) + 1` as `walk_*_records_c`. `read_qgrid_density_fd_c` validates Fortran record markers `m1=20, m2=4*n_dith3, m3=8*n_cells*size_ql` and handles both `size_ql=1` and `size_ql=16`.
- **Vectorized Triaxial MGE Quadrature (`mges.py:_intrin_spher_gl`):**
  - Derived the exact analytical radial integral $\int_{r_0}^{r_1} r^2 e^{-(r/c)^2} dr = \frac{c^2}{2}[F(r_0) - F(r_1)]$ with $F(r) = r e^{-(r/c)^2} - \frac{\sqrt{\pi}}{2} c \operatorname{erf}(r/c)$ — **100% analytically exact**. Direct comparison on `orblib_002_002` against Legacy `scipy.integrate.nquad` `mass_qgrid.ecsv` gives `max abs diff = 5.42e-19`, **`max rel diff = 2.59e-11`**.

### 2.2 Raw Saved Legacy-vs-Turbo NNLS Parity Evidence on Disk

| Test / Artifact on Disk | Archive | `chi2` | `kinchi2` | Diff vs Legacy Reference |
|---|---|---:|---:|---|
| Legacy Round-1 `orblib_001_001/ml02.66/` (`dr4grid`) | Legacy `.bz2` | `651,955.4326933622` | `610,356.9285316601` | reference |
| Turbo `hyb_exact_f64_a16` (`logs/nnls_hybrid_n13.log`) | Identical R1 | `651,955.4326917529` | `610,356.9285327463` | **`Δχ² = -1.61e-6`, `Δkin = +1.09e-6`** (`2.5e-12`) |
| Turbo `v2_exact_f64_a19` (`logs/nnls_v2b_n13.log`) | Identical R1 | `651,955.4326917529` | `610,356.9285327463` | **`Δχ² = -1.61e-6`, `Δkin = +1.09e-6`** (`2.5e-12`) |
| Turbo `v21_light_f64_n12` (`logs/nnls_v21_light_n12.log`) | `qgrid_light` m00 | `652,287.8424480855` | `610,581.9683119837` | **`+0.0000` vs v2 m00** |
| KKT checks (`logs/kkt_m00_v3.log`, `kkt_m06_v3.log`, `kkt_*_rep*.log`) | 5 models | `sum_w = 1.000000000000` | — | **`gap_sc = 1.61e-10` to `5.74e-8`**, `gap_lin = 0.0` |
| `TURBO_NOTES.md` claim: `m06_legacy_rep1` `Δχ² = +0.0013` | `m06_legacy_rep1` | `766,078.3113` (Legacy) | `667,397.0486` (Legacy) | **NOT SAVED ON DISK** (ad-hoc run not logged; parity already proven $10^3\times$ tighter above) |

---

## 3. Audit of Chunking, Merge, & Pool Orchestration (`orblib_chunks.py`, `model_iterator.py`, `orblib.py`)

- **`weighted_chunk_bounds` (`orblib_chunks.py:524–583`):** Uses `mild_graded` weights `(0.35: 1.45, 0.65: 1.35, 1.00: 1.00)` over energy shells. Guarantees strict 1-based contiguity (`start = prev_end + 1`), at least 1 orbit per chunk (`lo = prev_end + 1`, `hi = n_orbits - (n_chunks - 1 - k)`), and final chunk `end = n_orbits`. **Zero possibility of index shift, overlap, duplicate, or dropped orbit.**
- **`merge_files` & `merge_orbclass` (`orblib_chunks.py:164–330`):**
  - Verifies `qgrid` header `n_orbits` AND exact Fortran record count `QGRID_RECORDS_PER_ORBIT * n_orbits` across all chunk bodies AND leading/trailing record markers via `footer_offset`.
  - `merge_orbclass` verifies exact count `5 * dithering^3 * n_orbits` before atomic `os.replace`.
  - Streamed 8 MB copy (`merge_files`) avoids full-file RSS copies and installs atomically (`os.replace`).
- **`interpolgrid_ready` (`orblib_chunks.py:524–566`):** Validates magic (`315` for `interpolgrid_v3`, `3` for Legacy), exact byte size including `ghost_pad=2`, and trailing Fortran record marker, matching `ip_save()`'s atomic `rename` from `interpolgrid_v3.tmp.<pid>`.
- **Random-seed behavior across chunks (`orblib.py:778`):** Every chunk `c0..c{K-1}` receives the same `random_seed` (`4242`) in `orblib{tag}.in`. This is **identical to Legacy `PooledModelIterator` (`fcecd2f`)** (where `iter 2..5` ran 24 box / 4 tube chunks). Because `ran1` seeds `XOUT` phase offsets per dither, changing chunk counts (e.g. `24/4 → 16/12` or `1 → 16/12`) changes phase offsets on orbits after chunk 0 by standard MC realisation jitter, with zero systematic bias (`run12_v3_clean` Spearman `1.000000`).
- **Operational caveat (OpenMP/MKL fork safety):** `PooledModelIterator` in `dynamite-turbo` does NOT itself strip inherited `KMP_INIT_AT_FORK` / `KMP_AFFINITY` / `OMP_PROC_BIND` before creating `multiprocessing.Pool` (currently mitigated in caller scripts `active_gp_inference.py`, `run_counterfactual_batch.py`, `run_kamann_ml_proto.py`). Must be ported into `PooledModelIterator` for `v4`.

---

## 4. Audit of Patched Diagnostic Scripts & Unpatched Sibling Scripts

### 4.1 Just-Patched Scripts

1. **`experiments/fitstat/inference/gaia_anisotropy_feasibility.py` (Synced to `$W/dr4std/diagnostics/` at `Dec 15 10:58 UTC`):**
   - **`+14.3°` PA rotation (`_rotate_xy_to_kin_frame`, lines 45–59):** **VERIFIED EXACT.** Algebraically matches `orblib_f_new_mirror.f90:1641–1662` (`aperture_boxed_find` rotates by `-ap_box_rot`, so inverse rotation to galaxy `(vx, vy)` frame is `+ap_box_rot = +14.3°`). Empirically verified on raw data:
     - HST PM `med(vR)`: `-14.3° → +2.933`, `0° → +1.496`, **`+14.3° → -0.020 km/s`** (zero radial outflow, peak `|med(vT)| = 6.386 km/s`).
     - Gaia PM `med(vR)`: `-14.3° → +1.563`, `0° → +0.752`, **`+14.3° → -0.027 km/s`** (zero radial outflow, peak `|med(vT)| = 3.102 km/s`).
   - **Interlaced tube slicing (lines 393–395):** `slice(0, 2*n3, 2)` and `slice(1, 2*n3, 2)` **VERIFIED EXACT** against `orblib.py:3121–3125`.
   - **`pm_chi2` separation (lines 295–301):** `kinchi2 = kinchi2_incl_pm - pm_chi2`, `mass_chi2 += pm_chi2` **VERIFIED EXACT** against `weight_solvers.py:4898–4901`.
   - **CRITICAL STALE-ARTIFACT FLAG:** Local `gaia_aniso_results.json` and `gaia_anisotropy_diagnosis.png` are dated **`Dec 14 17:00`** (pre-patch!) — confirmed by `gaia_aniso_results.json` line 3 (`kinchi2 = 560,216.8`, still including `pm_chi2 = 544.5`) and line 94 (`hst_pm_vT_data_med = -6.1794`, the unrotated `0°` value!). **Do NOT cite or publish numbers/plots from those files until re-run with the patched script.**

2. **`experiments/fitstat/kamann_ml/kamann_logistic_ml.py` (Synced to `$W/dr4std/diagnostics/` at `Dec 15 10:58 UTC`):**
   - **`L_weights` Tikhonov-NNLS fix (lines 33–73):** **VERIFIED WORKING.** Tested directly on $\omega$ Cen's 14-Gaussian `mge.ecsv`: `max_rel_err = 0.344%` (`kam01`), `0.896%` (`kam02`), `0.483%` (`kam03`), with `min(w_j) > 1.0017` and zero clipped/zeroed Gaussians.
   - *Minor note:* `basis` uses sphericalized `L / (2*pi*sig^2)**1.5` (omitting `1/(p_j * q_int_j)` on the flattened `q=0.766` Gaussian `j=9`), which is fine for `<1%` exploratory profiles; for Paper-2 triaxial production, include `1/(p_j * q_int_j)`.

### 4.2 Unpatched Bugs Still Present in Sibling Scripts

| Script | Severity | Exact Unpatched Bug(s) |
|---|---|---|
| `kamann_ml/run_kamann_ml_proto.py` (also `$W/dr4std/diagnostics/`) | **HIGH (active job queued on `astro-node-13`!)** | 1. **Line 230:** `ev['kinchi2'] - 555648.3` hardcodes the **old unpatched** `007_001` `kinchi2 + pm_chi2` (`554,663.0 + 985.3`), while `ev['kinchi2']` now imports the **patched** `_eval_weights_unweighted` (without `pm_chi2`) → injects a **spurious `-985.3` bias** into printed `d701`! (Line 201 uses the right `554,663.03`.)<br>2. **Line 184:** `ws.solve(orblib, ignore_existing_weights=True)` for `w_gaia=10` **overwrites `orbit_weights.ecsv`** in the model dir (`weight_solvers.py:4952`) with `w_gaia=10` weights!<br>3. **Line 231:** Prints raw `chi2_by_tag['set1/']` etc., which include per-set `pm_chi2`. |
| `inference/audit_iter6_deep_observables.py` | **HIGH** | 1. **Lines 232–237:** Contiguous tube slicing `w[:n3]` / `w[n3:2*n3]` (splits inner vs outer energy shells, NOT `+L`/`-L`! Saved `part2_deep_audit.json` falsely records `tube_pos = 0.022%`, `tube_neg = 98.04%`!).<br>2. **Lines 213–216:** Omits subtracting `pm_chi2_check` from `recomp_kin` (`part2_deep_audit.json` shows `delta_recomp_kin == pm_chi2_check` to 0.1 across all 5 models: `+544.5` to `+1,010.5`). |
| `inference/diff_cf01_vs_701.py` | **MEDIUM** | 1. **Lines 248–253:** Reports raw `chi2_by_tag['set0/'..'set4/']` WITHOUT subtracting per-set `pm_chi2` (`665.5` in `007_001` HST, `600.3` in `cf01` HST; `-72.0` total `pm_chi2` delta leaks into kinematic diffs).<br>2. **Line 175:** `rings` stops at `R = 320"`, **silently dropping 16 outer HST bins (`R = 320"–372.5"`) carrying `7,411.8` chi2** (`1,390` bins summed vs `1,406` total HST bins). *(Verified clean: `r_hst`, `_s2d`, and `tubes/boxes` total split are unaffected by PA or interlacing.)* |
| `inference/audit_iter6_turbo_models.py` | **MEDIUM** | **Line 91:** Regex `Number of times inside rmin:` only matches Turbo v3 logs, reporting false `0` on Legacy. |
| `inference/plot_2d_kinematic_maps.py` | **LOW/MED** | **Lines 118, 120, 146–148:** Plots galaxy-frame `sigma_x / sigma_y` on unrotated sky `(x, y)` coordinates (`14.3°` frame misalignment for HST & Gaia PM). |
| `inference/plot_enclosed_mass_and_fixed_sbh.py`, `plot_goold26_synthesis.py`, `run_counterfactual_batch.py` | **CLEAN** | Audited line-by-line: sphericalized enclosed-mass `erf`/`gammainc` formulas match `dynamite_analysis.profiles`; `run_counterfactual_batch.py` cleanly rescales `vxrange/vyrange` by `5.25/5.494` for D=5.25 kpc and uses clean fork env. |

---

## 5. Audit of `experiments/fitstat/turbo_v4/` (Ready vs Premature)

- **Tier 1A (`v4_patches/pack_strided_pm_tiled.c` + C-contiguous `int_dsyrk` `sp_thresh=4000` + fork-safe env strip):** **READY FOR `v4` (post-Paper-1).**
  - `pack_strided_pm_tiled.c` is clean, race-free (`OTILE=64`), handles `econ == 0`, and verified bit-exact (`max_err = 0.0`) with `tier1a_results.json` matching `chi2` to `1e-10`. *(Small improvement before landing: add `row_nnz` output directly inside `pack_strided_pm_chunk_f32_to_f64` so `NormalEquationAccumulator.add` avoids a redundant `count_row_nnz` pass.)*
- **Tier 1B (`v4_patches/dprkn_integrators.f90` — `DPRKN8`):** **PREMATURE — BLOCK FROM `v4` MERGE UNTIL VALIDATED.**
  1. **Unreported `+6,814.2` `mass_chi2` Jump:** `results/e2e_dprkn8_summary.json` records `delta_kinchi2 = +265.3` **AND `delta_chi2_tot = +7,079.5` (`Δmass_chi2 = +6,814.2`)** — yet `TIER1_TIER3_V4_ROADMAP.md` line 34 ONLY reports `Δkinchi2 = +265.3` and completely omits `Δchi2_tot`! While `dithering=1` `Seed A` vs `Seed B` `delta_tot_AB` is `-23,979` (`tier3b_eim_summary.json`), a `+6,814` shift cannot be dismissed without a `dithering=3` multi-model parity check.
  2. **Lower-Order Dense Output:** `DPRKN8` uses $O(h^6)$ quintic Hermite (position) and **$O(h^4)$ cubic Hermite (velocity)** vs `DOP853`'s $O(h^8)$ continuous dense output (`CONTD8`). On large adaptive steps (`h` near apocenter or plunging box pericenter), $O(h^4)$ velocity interpolation error can systematically broaden or shift velocity histograms — must be tested directly against `DOP853` at `dithering=3` on `007_001` and `m10 (q=0.205)`.
  3. **Incomplete Validation:** Only benchmarked on 1 model (`m00`) at `dithering=1`; zero `dithering=3` end-to-end tests, zero low-`q` tests, zero rotating-bar (`Omega != 0`) fallback unit tests.
- **Tier 3B (`eim`-floor `1e-4`):** **PROPERLY DEFERRED TO PAPER 2** (alters objective function & slows ADMM ~3×; never mix into Paper 1).
- **Tier 3A (MF-GP at `dithering=1`, 45k orbits):** Properly rejected (`14k` LF→HF RMS).

---

## 6. Final Sign-Off Table & Minimal Decisive Verification Tests

| Component | Verdict | Rationale / Conditions |
|---|---|---|
| **`dynamite-turbo v3` Fortran Integrator** (`interpolpotent.f90`, `dmpotent.f90`, `orblib_f_new_mirror.f90`, `dop853.f`) | **SAFE FOR PAPER 1** | $565\times\text{–}896\times$ more accurate than Legacy; exact `a = -grad Phi`; `rmin_hits` proven to be a Legacy logging omission; `run12_v3_clean` Spearman `1.000000`, `0/0` failed, zero bias. |
| **`dynamite-turbo v3` Exact-`float64` NNLS & Streaming I/O** (`weight_solvers.py`, `_fast_orblib.c`, `mges.py`) | **SAFE FOR PAPER 1** | Verified `Δχ² = -1.61e-6` (`2.5e-12`) against Legacy on identical `orblib_001_001` archive; KKT duality gap `<= 5.7e-8`; `mges.py` GL exact to `2.59e-11`. |
| **Chunking & Merge** (`orblib_chunks.py`, `PooledModelIterator`, `orblib.py`) | **SAFE FOR PAPER 1** | Strict contiguous partition, record-count & orbclass-count validated, atomic install. *(Port `KMP_*` fork-env strip into `PooledModelIterator` in `v4`.)* |
| **`cf01_mbh_100` vs `007_001` Attribution** | **CONDITIONAL (science sound; optional 1-model Legacy check)** | Ruled out as a `v3` bug by 4 lines of evidence (physical box-orbit scattering). If a referee will scrutinize the `-9,182 mass / -5,480 kin` drop, run Test 1 below. |
| **`gaia_anisotropy_feasibility.py` & Outputs** | **CONDITIONAL (code SAFE, outputs STALE)** | Patched code is verified bug-free, **but `gaia_aniso_results.json` and `gaia_anisotropy_diagnosis.png` are pre-patch (Dec 14 17:00)** and must be regenerated before citation. |
| **Sibling Diagnostic Scripts** (`run_kamann_ml_proto.py`, `audit_iter6_deep_observables.py`, `diff_cf01_vs_701.py`) | **BLOCK (until patched)** | Active `-985.3` hardcoded offset + `orbit_weights.ecsv` overwrite in `run_kamann_ml_proto.py`; unpatched contiguous tube slicing & `pm_chi2` leakage in `audit_iter6_deep_observables.py`; `pm_chi2` leakage & 16 dropped outer HST bins in `diff_cf01_vs_701.py`. |
| **`turbo_v4` Tier 1A** (`pack_strided_pm_tiled.c`, `int_dsyrk`, fork guard) | **SAFE FOR `v4` (post-Paper-1)** | Bit-exact (`0.0` error), verified `1e-10` chi2 parity. |
| **`turbo_v4` Tier 1B (`DPRKN8`)** | **BLOCK FOR `v4`** | Unreported `+6,814` `mass_chi2` shift in `e2e_dprkn8_summary.json`, $O(h^4)$ velocity dense output, and zero `dithering=3` multi-model validation. |

### Minimal Decisive Verification Tests

1. **For `gaia_anisotropy_feasibility.py` (REQUIRED before citing Gaia anisotropy numbers/plots):** Re-run the patched `gaia_anisotropy_feasibility.py` on `007_001` and regenerate `gaia_aniso_results.json` + `gaia_anisotropy_diagnosis.png` (~12 min).
2. **For `run_kamann_ml_proto.py` (REQUIRED before reading its summary output on `astro-node-13`):** Fix line 230 (`555648.3 → 554663.0303`), preserve `orbit_weights.ecsv` before the `w_gaia=10` re-solve, and subtract per-set `pm_chi2` in `diff_cf01_vs_701.py` (plus extend HST outer ring `200–320"` → `200–400"` to capture all 1,406 bins).
3. **For `cf01` vs `007_001` (OPTIONAL referee-proofing test, ~1.5 h @ 32 cores):** Run **one** unmodified Legacy (`dynamite-escape-feasibility/legacy_fortran`) integration + NNLS of `cf01_mbh_100` (and compare against Legacy `007_001` or Turbo `cf01`). Confirming `Δmass_chi2 ≈ -9k` and `Δkinchi2 ≈ -5.5k` in unmodified Legacy closes any conceivable referee objection about Turbo v3 forever.
4. **For `turbo_v4` `DPRKN8` (REQUIRED before any `v4` merge):** Run a 3-model `dithering=3` parity test (`007_001`, `cf01`, `m10 q=0.205`) comparing `DPRKN8` vs `v3 DOP853` on **both** `kinchi2` AND `mass_chi2` (and verify velocity-histogram residuals vs $O(h^4)$ cubic Hermite dense output) plus a rotating-bar (`Omega != 0`) fallback unit test.
