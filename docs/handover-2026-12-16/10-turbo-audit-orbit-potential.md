# 10 — Audit of the DYNAMITE speed-up: orbit integration and potential layer

Auditor: Claude (subagent), 2026-12-16. Read-only audit of the git objects in `/Users/pesmith/research/dynamite`, plus read-only ssh to astro-node-10.
Scope: `legacy_fortran/*` (interpolpotent, dmpotent, orblib_f_new_mirror, dop853, Makefile), the IC path, PSF draws, histogram and qgrid accumulation.
Out of scope: NNLS, the C I/O library, pool orchestration, and the 184-model grid ranking (another agent is checking that).

Base = `6aa90a7` (the parent of fcecd2f). Production head = `e7596e8`. The only commits that touch `legacy_fortran/` are ab3d782, 1d60e41 and 5c684c2 (verified with `git log -- legacy_fortran` on the node fork).
Status labels: VERIFIED = I checked it myself; CLAIM = Gemini's number, not reproduced; UNVERIFIED = open.

## 1. Summary verdict

> **Update 2026-12-16, late (§7).** T2 shows that legacy's force error is 1e-4 of the *total* force but 10–30% of the stellar force inside the IMBH sphere, and that legacy's table is non-conservative at about 1e-4. T1 shows real per-orbit differences. They are strongest in the outer-shell tubes, where legacy's energy errors are about 5× larger, and they point to the legacy table as the cause. Production is the more accurate side. The remaining risk is the **mixed 52-legacy / 132-production grid** (T3 sizes it). T1x, prepared, separates the table from `dither_rtol` inheritance.

- **The potential change is a strict accuracy improvement, and its residual error is negligible. The one non-exact part is the core approximation.**
  - Legacy: trilinear interpolation of `log(-a_i/x_i)` on 640x64x64, with the BH, DM and sBH inside the table. Legacy logs (VERIFIED, orblib_003_000) print max/mean relative force error 2.22e-4 / 2.22e-5.
  - Turbo: C2 tricubic B-spline of the stellar+sBH MGE force only, with the Plummer BH and DM added analytically using the same softening. Turbo logs (VERIFIED, orblib_012_000) print 2.93e-7 / 2.11e-8.
  - Inside r_min = 0.00316 arcsec (VERIFIED: the T2 probe prints r_min = 3.1623e-3"), turbo replaces the exact MGE force with a harmonic core. Its logged error at r_min is 4.9e-7, and it applies only where the IMBH dominates.
- **Every histogram, projection and qgrid change I could read is EXACT or ROUNDOFF.** That covers the fused direct-to-bin store, aperture culling, the qgrid octant LUT, `CONTD8_ALL6`, the fused projection matrix and the persistent file handles.
- **The changes that alter the result are not bit-exact, but none lowers accuracy:**
  1. the new force field;
  2. dither_rtol inheritance, which only ever tightens RTOL;
  3. the 65,536-value Gaussian pool for PSF draws. This is live in production for LVM (PSF sigma 1.0 arcsec); the other four sets have sigma 0.
- **Flags.** `-ffast-math` was already in legacy. The only change is `-ftree-loop-linear` replaced by `-flto` (ROUNDOFF). Both binaries were built with the same compiler, GCC 11.5.0 (Red Hat 11.5.0-14) (VERIFIED, `strings`).
- **The kinchi2 question cannot be answered from run12. "Turbo = legacy within noise" is consistent with the data but is not a demonstrated equivalence.**
  - Turbo and legacy at the same seed are *not* paired realisations. Legacy draws its LVM PSF deviates from `ran1` on every dither, and retries consume extra phase draws. Turbo does neither. So dithers 2–27 of each bundle get different sampling phases in the two codes.
  - Every pairwise same-code realisation difference I can find for the two models with replicas (m00, m06) is 0.8k–7.7k in kinchi2 (section 3.4). Same-code seed changes are as large as the turbo−legacy differences, or larger.
  - Mean d_kin = −112, sample SD 638, n = 12, SE 184. So any systematic is bounded at about |mean| < 0.4k, about 0.06%. That bound is about the size of the 2.1k top-5 spread near the optimum.
  - The test has **no power to detect a model-dependent systematic of order 10³**, the scale that matters for ranking.
  - On m06 the five independent production realisations average **+3.4k above the two legacy ones**.
    - Welch t ≈ 2.3, but the legacy SD comes from n = 2 and is unreliable.
    - With a common sigma of about 3.0k, t ≈ 1.3.
    - This is borderline evidence of a positive production offset on m06: neither established nor excluded.
- **Decision-relevant non-bugs:**
  - (a) `qgrid_light_only` is on in production, so **none of the 132 turbo models stores intrinsic velocity moments or orbit-type cells**. Any beta(r) or intrinsic-rotation figure needs that model re-integrated.
  - (b) Turbo libraries are not chunk-layout invariant for LVM histograms: the PSF pool is seeded per process. Legacy was.

Bottom line: I found no BUG that changes production results. One item remains open (F1): whether the model-to-model kinchi2 difference is "scientifically negligible". It stays open until a phase-locked A/B test exists. Tests T1–T3 below are built, smoke-tested and ready to launch. A measured T2 result on the best model: the spline error relative to the MGE-only force is ≤ 4.3e-7 inside the IMBH sphere (0.1–5"), and the non-conservative work error is ≤ 1.3e-7. The open decision (F2) concerns `qgrid_light_only`.

## 2. Hunk-by-hunk classification

Line numbers are in the e7596e8 files.

### 2a. `legacy_fortran/interpolpotent.f90` (rewritten in ab3d782, then 5c684c2)

| lines | change | class | notes |
|---|---|---|---|
| 11 | grid 640x64x64 (theta, phi equal-angle) → 320x56x32 in (ln r, eta = abs(z)/(abs(z)+rho), xi = abs(y)/(abs(x)+abs(y))) | APPROXIMATION (more accurate) | error budget in 3.1 |
| 204–275 `ip_setup_grid` | tabulates `(rc^3 + r^3)·(-a_i/x_i)` of **`tp_accel` only** (the MGE, which in production includes the 11 sBH Gaussians); the radial domain formula is identical to legacy (r_min = min(sigobs_min/10, 10^rlogmin·0.01), r_max as legacy); the end nodes are offset by 1e-6 in eta and xi to avoid 0/0 | APPROXIMATION | the r_min/r_max formula is unchanged (VERIFIED by reading); the end-node offset is a source of error of order 1e-6 at the symmetry planes, unmeasured (T2 covers it) |
| 83–156 | B-spline prefilter: natural BC in ln r, zero-slope BC in eta and xi | EXACT (as an interpolant) | I checked the BC algebra: c0 = 2c1 − c2 gives S(node 1) = c1 = f1, and zero slope implies c0 = c2. The zero-slope BC is exact for the even symmetry at eta, xi in {0, 1}. "exact even-symmetry ghost cells" overstates it: only the first derivative is matched, which is all that is needed |
| 158–202 `ip_init_recip` | harmonic core `a = -k_i x_i` for r < r_min, sampled at 0.7 r_min on the diagonal; enabled only if the error at r_min is < 1e-4 | APPROXIMATION | legacy used exact `dm_accel` there. Logged error 4.92e-7 (VERIFIED in the orblib_012_000 log). r_min = 0.00316" ≪ the smallest MGE sigma, 1.94" |
| 277–323 `ip_testaccuracy` | 7×400 stratified points; fails if max > 1e-4 or mean > 1e-5 (legacy: 1e-2 / 1e-4) | EXACT (stricter gate) | it tests the **total** force, so at r < ~5" the BH masks spline error; T2 measures the MGE-only error |
| 325–405 `ip_accel` | tricubic evaluation + `bh_and_dm_accel` (line 404) on every branch; outside r_max: exact `tp_accel` + analytic BH/DM (legacy: `dm_accel`, the same sum) | APPROXIMATION (spline part), EXACT (BH/DM part) | index clamps ir ∈ [1, nR−1] stay inside the ghost cells 0..n+1 (VERIFIED) |
| 414–456 | file `interpolgrid_v3`, magic 315, written via tmp + rename | EXACT | a cached grid from another potential is caught only if the mismatch exceeds 1e-4; same weakness as legacy, harmless with per-model directories |
| removed | legacy `ip_accel` / table of log(-a/x) including the BH | — | — |

### 2b. `legacy_fortran/dmpotent.f90`

| lines | change | class | notes |
|---|---|---|---|
| 800–874 `bh_and_dm_accel` | analytic Plummer BH with **the same `softl_km` softening** (`-G M x/(d sqrt d)`, d = r² + a²); NFW, Hernquist, cored-log, gNFW and sBH (`sbh_present`) branches copied from `dm_accel` | ROUNDOFF | `(d)^(-3/2)` vs `1/(d·sqrt d)`. The early return at r2 ≤ 0 (line 818) avoids the NaN legacy would produce at the exact origin |
| 694–797 | `dm_accel_nobh`, `bh_accel` | dead code | not called (grep) |

Production potential (VERIFIED, `infil/parameters_pot.in` of orblib_012_000):
- 25 MGE Gaussians: 14 stellar plus 11 dark-remnant sBH Gaussians (q = 0.9999, sigma 1.94–231 arcsec);
- Plummer BH with softening 0.01 arcsec;
- DM type 1 (NFW) with f = 1e-6.

So in production the sBH is **inside the spline**: `sbh_present` (type 6) is not used. The "analytic sBH" path in TURBO_NOTES is unused here, and the sBH force carries the spline error. That is fine given the smallest sigma of 1.94".
Energy is checked with exact `dm_potent`, unchanged, and it uses the same BH softening as the force.

### 2c. `legacy_fortran/orblib_f_new_mirror.f90`

| lines | change | class | notes |
|---|---|---|---|
| 105–146 `random_gauss` | per-process pool of 65,536 Box-Muller N(0,1) values (filled once from `ran1`), indexed by xoshiro256+ (bits 16–31 and 32–47) | APPROXIMATION + reproducibility change | live for LVM only (psf 3, sigma 1.0" = 8.2e11 km > the 1 km threshold). Budget in 3.3. Breaks legacy's "draws depend only on orbit index" property (see F3). Signed int64 wraparound in xoshiro is formally undefined in Fortran (works in gfortran) |
| 427, 580–582, 682 | `integrator_dither_rtol`: reset to `accuracy` (1e-5) at each bundle; after an energy-check retry, later dithers of the same bundle start at the tightened RTOL | APPROXIMATION (accuracy-monotone) | never looser than legacy. It carries integrator state across dithers, which legacy deliberately avoided for the step size only. Gemini ablation m06_nodither: Δkin = +48 at the same seed (VERIFIED from `fix_interp/m06_nodither` all_models: 667,587.5 vs 667,635.5) |
| 652–656, 379–381 | DOP853 counters; `ip_stop` now called | EXACT | count_Rmin includes the 400 test points (cosmetic) |
| 855 + dop853.f:879 | `CONTD8_ALL6` | EXACT | same Horner expression as `CONTD8` with ND = NRDENS = 6 and the identity ICOMP (VERIFIED against dop853.f:852–875) |
| 1140–1163 | projection: precomputed 2×3 / 1×3 coefficient rows, PM rotation by psi folded in | ROUNDOFF | algebra checked term by term: r11 = s_psi·vx1 − c_psi·vy1, ..., r23 = s_psi·vy3 |
| 1373–1393 | `psf_needs_conv` (sigma > 1 km), `psf_max_pad` = 7 sigma | EXACT | the threshold is identical to legacy `psf_gaussian` (sigma > 1.0_dp in km after conversion) |
| 1670–1709 | `aperture_boxed_overlaps` culling with the rotated corners of the orbit's projected bounding box ± pad | EXACT | the rotated rectangle contains every rotated point; with a pool max abs(z) of about 4.3–4.6 sigma < 7 sigma, no in-aperture photon is ever culled; `h_n_stored` is still incremented (lines 3381, 3392, 3402), so the normalisation is unchanged |
| 2352–2445 `histogram_boxed_store_fused` | box find + Voronoi `bin_order` + velocity bin in a single pass | EXACT (counts), ROUNDOFF (bin edges) | conditions are the logical negation of legacy `aperture_boxed_find`; integer counts summed directly into bins equal legacy's post-hoc `binning_add_it_up` (integer-valued doubles, exact). Velocity bin uses `(v−beg)·(1/width)` instead of `/width` (a 1-ulp edge difference; fast-math legacy may already do this). Uses **per-aperture** velocity grids; legacy used the grid of the last aperture sharing the PSF. Identical here, because production has one aperture file per PSF (VERIFIED, orblib.in). Not NaN-safe (a NaN position would index out of range); legacy would drop it. LOW |
| 2152–2244 | histogram layout transposed to (vel, ap); sparse writer finds the first/last nonzero | EXACT | same records |
| 2517–2555 | `h_blocks = bin_max` when binned | EXACT | memory only |
| 2669–2690, 2815–2968 | `qgrid_light_only` (env `DYNAMITE_QGRID_LIGHT_ONLY`); octant LUT `jlut` instead of the 8-way loop | EXACT for moment 0; **drops moments 2–16** | I checked all 8 `jlut` entries against `psgn1`. A py = 0 point counts twice, as in legacy (its two contributions are summed in a different order, ROUNDOFF). The Omega ≠ 0 path is unchanged |
| 2994–3247 | persistent output handles; flush and status file every 100 orbits | EXACT (output) | only matters if a killed orblib is resumed: up to 99 orbits written beyond the status count. DYNAMITE reintegrates rather than resuming (not checked exhaustively). LOW |
| 3365–3410 `run` | culling + fused store; PSF draw skipped when no aperture is hit | EXACT, apart from the pool (above) | in turbo, skipping draws for missed apertures changes the pool's xoshiro stream (statistically irrelevant) |

### 2d. Build, ICs, Python side of this layer

| item | class | evidence |
|---|---|---|
| Makefile: `-ftree-loop-linear` → `-flto` (`-ffast-math -O3 -march=native` unchanged) | ROUNDOFF | the fast-math semantics were already there; LTO adds cross-module inlining (`ip_accel` into derivs) and may reassociate |
| Legacy binaries used by iters 0–5: `/nexus/.../pesmith/dynamite-escape-feasibility/legacy_fortran` (built 2026-11-05) | EXACT w.r.t. the 6aa90a7 sources | VERIFIED: `cmp` of every `*.f90 sub/*.f sub/*.f90 Makefile` against `dynamite-6aa90a7/legacy_fortran` shows no difference |
| Turbo binary `dynamite-turbo/legacy_fortran/orblib_new_mirror`, mtime 2026-12-13 12:55:07; commit 5c684c2 at 12:57:49 | UNVERIFIED source identity | built 2.7 min before the commit, from the working tree. Every production iter-6+ log prints the 5c684c2-only strings ("Tricubic B-spline stratified test", "Pure-MGE harmonic core"), and the earliest iter-6 orblib.log is 2026-12-14 07:31, after the build |
| 3eadfe6: `create_fortran_input_orblib` before parallel start_grid | EXACT (fixes ordering) | VERIFIED: `begin.dat`, `beginbox.dat`, `parameters_pot.in` and `orblib*.in` of run12 models 000_000 and 000_006 are byte-identical to their legacy references 001_001 and 002_002. The run12 files were regenerated (mtime Dec 13 vs Dec 10), so IC generation is deterministic and unchanged |
| chunking (fcecd2f, mild_graded 16/12 vs energy_graded 24/4) | EXACT for legacy; not exact for turbo LVM | the per-orbit reseed uses the **global** orbit index (`integrator_current` starts at `starting_orbit`), so legacy results are chunk-invariant. Gemini Auditor C's statement that changing the chunk count changes phases is wrong for legacy. In turbo, only the PSF pool breaks invariance |
| `mges.py` `_intrin_spher_gl` | out of layer | the formula checks out (radial integral exact, angular Gauss-Legendre with n = 16/24). The radmass path now uses a single octant cell with 24 points; untested at the flattest q_intr. Hand to the NNLS/mass-constraint layer |

## 3. Error budgets

### 3.1 Force error (spline + core)

- **Legacy, VERIFIED from production logs.** The 20,000-point random test gives max 2.22e-4, mean 2.22e-5 relative total-force error (orblib_003_000, identical in all 28 chunk logs).
- **Turbo, VERIFIED from production logs.** The stratified test gives max 2.93e-7, mean 2.11e-8 (orblib_012_000). Harmonic-core error at r_min is 4.92e-7.
- **Radial profile, CLAIM** (`experiments/fitstat/speed/validation_data/prof_leg_m00.txt` / `prof_v3_m00.txt`, produced by `$W/dr4std/inv/fix_interp/profile_force.f90`):
  - Legacy RMS error peaks at 7.7e-5 at r ≈ 0.009" and at 7.0e-5 at r ≈ 61". It is 3–9e-8 near 1".
  - Turbo is below 1e-12 for r < 0.03" (BH-dominated) and ≤ 4e-7 elsewhere.
  - Caveat: this profile measures **total** force against `dm_accel`. For r ≲ 1" the Plummer IMBH (1.2e4 Msun, a = 0.01") dominates, so the profile says little about the stellar-force error near the IMBH. T2 separates the two.
- **Size of the effect.** CORRECTED in §7: inside the IMBH sphere, legacy's error relative to the *stellar* force is about 10–30%, not about 1e-4. A relative force error of 1e-4 (legacy) or 1e-7 (turbo) changes orbital frequencies by about the same fraction. Over 200 periods that is a phase drift of at most about 0.13 rad (legacy) and 1e-4 rad (turbo). Histograms are time averages, so this is negligible next to the 50,000-point sampling noise in both codes.
- **The force-field smoothness matters more than its accuracy.** Legacy's trilinear table is only C0, and its force is not the gradient of the `dm_potent` used in the 1% energy check. That is why legacy needed about 1.1–1.6 retries per box dither:
  - legacy: 431,481 box retries / 405k dither integrations (orblib_003_000);
  - turbo: 11,691 (orblib_012_000).
  - Run12 per-model retries agree: legacy 315k–673k box retries, turbo 6.3k–19.2k (VERIFIED from run12_v3_summary.json).
- **Conclusion.** The turbo field is closer to the exact MGE+BH potential by about three orders of magnitude, and it is C2. **No error budget is needed against legacy; the residual error relative to the exact potential is below 1e-6** T2, measured on the best model: max error relative to the MGE-only force 4.3e-7 at 0.1–5", 3.5e-7 at 5–100", 1.2e-7 beyond; non-conservative work error ≤ 1.3e-7.

### 3.2 Integrator tolerance

- RTOL = ATOL = 1e-5 nominal, with the 1% energy gate unchanged.
- Inheritance only lowers RTOL, so each dither is at least as accurate as legacy.
- Measured effect at fixed seed on m06: Δkinchi2 = +48 (VERIFIED). That is 0.007%, below every realisation difference in 3.4.
- Caveat for statistics:
  - "37.9× fewer retries" mixes two causes: the smoother force (the bulk) and inheritance, which suppresses repeat failures within a bundle.
  - Energy errors of accepted orbits are never logged in either code, so per-orbit energy conservation is **not measured**. The only guarantee is the < 1% gate. T1 adds the logging.

### 3.3 PSF Gaussian pool (LVM only)

- With 65,536 samples, the pool mean is off by about 0.0039 sigma and its variance by about 0.55% (1 sigma). The effective PSF sigma is therefore 1.000 ± 0.003 arcsec. The tails are truncated at the pool maximum, about 4.3–4.6 sigma.
- Compared with the LVM aperture size (tens of arcsec, per Gemini; not verified), this is negligible: **< 0.3% of a 1" PSF**.

### 3.4 Realisation noise vs d_kin (the run12 question)

All values below are VERIFIED from `all_models.ecsv` in `$W/dr4std/inv/fix_interp/*`, `run12_v3_summary.json` and `models_cmp.json`. kinchi2 values:

| model | legacy realisations | turbo realisations |
|---|---|---|
| m06 (orblib_002_002, q = 0.238, M_BH = 35.6k) | 668,699 (4242); 667,397 (4243, ml ×(1+1e-6)) | 667,636 (v3, 4242); 667,587 (v3 no-inherit, 4242); 669,503 (4243); 671,626 (4242, ml+1e-6); 672,974 (4243, ml+1e-6); 675,357 (4244, ml−1e-6); 671,080 (earlier turbo build, 4242) |
| m00 (orblib_001_001, M_BH = 71k) | 610,357 (4242) | 611,390 (v3, 4242); 609,303 (4243, ml+1e-6); 610,582 (earlier build) |

- **Same-code realisation differences are 1.3k–7.7k on m06 and 0.8k–2.1k on m00.** Turbo v3 against the earlier turbo build, per model: SD 1,155 over 12 models (642 without m06), range −3,444..+942.
- **d_kin (turbo − legacy at seed 4242):**
  - mean −112, sample SD 638, range −1,064..+1,033;
  - correlation with log M_BH r = 0.41 (n = 12, not significant);
  - the largest |d_kin| values belong to m06 and m00, the two models with the largest same-code scatter.
  - mean d_mass = −95, SD 627.
- **Interpretation.**
  - d_kin is the same size as same-code differences. So run12 is *consistent with* the code change adding nothing beyond realisation noise. Realisation noise is heteroscedastic, about 0.5k–3k by model.
  - The run12 design cannot separate a code effect smaller than about 1–2k per model. The mean bias is bounded at |b| ≲ 370 (2 SE).
  - **m06, production vs legacy.**
  - Only independent production draws count: 4242; 4243; 4242 with ml×(1+1e-6); 4243 with ml×(1+1e-6); 4244 with ml×(1−1e-6). These give mean 671,419 and SD 2,998.
  - The no-inherit run (a re-run of the 4242 draw, Δ48) and the earlier-build run (a different code version) are excluded.
  - Legacy (n = 2): mean 668,048, SD 921.
  - Difference +3,371. Welch SE 1,490 (t = 2.26), or with a common sigma SE 2,508 (t = 1.34).
  - **Borderline**: it needs at least three legacy seeds (T3) to resolve.
- **The whole difference sits in the orbit layer plus the NNLS precision settings.** `weight_solver_settings` in `config_pooled.yaml` (legacy grid, `run_one_legacy.py`) and `config_turbo_v3.yaml` are identical in statistic, ridge (0.03), `admm_free_p` and `admm_tol` (1e-10). Production only adds `gram_active_cols`, `gram_syrk_dtype: float64` and `admm_precision: float64`. Gemini reports that change as Δχ² ≈ 1e-6 on identical archives (CLAIM; the NNLS auditor should confirm). So run12 d_kin and T3 measure the orbit-layer change.
- **Chaos sets the floor.** `m06_ml_only` vs `m06_v3` used the same code and seed, with ml changed by 1e-6, and differ by +4.0k. A relative perturbation of 1e-6 already decorrelates the chaotic (box) orbits completely. Legacy's force error of about 1e-4 guarantees the same, so the two codes can never be paired by seed. Only distributions can be compared.
- **The `$W/noise/*` replicas are not usable for this question.** Their configs use `statistic: laplace` and the prod per-star pack, and their kinchi2 is about 17k, not about 600k.
- **The "±1,302 legacy jitter" in TURBO_NOTES is one legacy pair (m06), not a distribution.**

## 4. Tests prepared

All tests are in `$W/audit_turbo/orbit_potential/` (W = /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat). Exact launch commands are in `README.txt` there.
- Nothing writes into production directories: model inputs are copied, or symlinked read-only for `begin*.dat`.
- The model is the current best grid model, `orblib_012_002` (kinchi2 553,258).

**Built and run by me (node-10, single core, under 3 min each):**
- `build.sh` builds both codes from source with each tree's own Makefile flags. It produces:
  - a patched `orblib_new_mirror`;
  - a `probe_force` binary.
  - BUILD_OK.
  - Side finding F5: the legacy Makefile does not compile on the node's GCC 11.5. `-ftree-loop-linear` needs isl ("Graphite loop optimizations cannot be used"). build.sh drops the flag. The patched legacy binary is 465,416 B, against 465,208 B for the Nov-5 production legacy binary, which suggests production was built the same way.
- **T2, production half: done.** Result in `t2/turbo/probe.out`, model 012_002, 64 radial bins from 1e-4 to 1e4 arcsec, 600 points per bin:

  | r [arcsec] | max err_tot | max err_star (any class) | mean err_star (generic) | max err_star, z ≈ 0 plane | max err_star, y ≈ 0 plane |
  |---|---|---|---|---|---|
  | 1e-4 – 0.00316 (harmonic core) | 2.1e-12 | 1.7e-4 | 1.3e-4 | 1.7e-4 | 1.7e-4 |
  | 0.00316 – 0.1 | 8.0e-16 | 4.2e-8 | 2.5e-9 | 4.0e-8 | 4.2e-8 |
  | 0.1 – 5 (IMBH sphere) | 1.1e-7 | 4.3e-7 | 1.9e-7 | 4.3e-7 | 4.3e-7 |
  | 5 – 100 | 2.6e-7 | 3.5e-7 | 1.7e-7 | 3.4e-7 | 3.5e-7 |
  | 100 – 1e4 | 1.1e-7 | 1.2e-7 | 2.9e-8 | 4.9e-8 | 1.2e-7 |

  - err_star is the interpolation error divided by the MGE-only force, so the IMBH does not mask it.
  - The 1e-6 end-node offsets cause no degradation at the symmetry planes.
  - The path work error measures non-conservativeness: ∫a·dx along radial rays against the `dm_potent` difference.
    - 0.1–5": 4.9e-8 for the spline, against 1.1e-11 for the same quadrature on the exact force.
    - 5–1e4": 1.3e-7 against 2.1e-11.
  - Inside r_min, err_star is 1.7e-4 between the harmonic core and `tp_accel` at r ≪ r_min. I have not determined whether this is core error or `tp_accel`'s own small-r inaccuracy (its comment warns of cancellation). It is physically irrelevant, because the IMBH force there exceeds the stellar force by > 1e6 (err_tot ≤ 2e-12).
- **T1 smoke test: done.** Production code only, shell 15, 2 bundles, both families, both phase shifts. The binary runs, the parser reads all three outputs (L1(self) = 0), and the per-bundle phase-noise L1 values are:
  - tube: LOSVD 2e-4, PM 1.4e-3, qgrid 1e-2;
  - box: LOSVD 4.6e-4, PM 2.6e-3, qgrid 2e-2.
  - The energy log works. An incidental measurement: accepted **box** integrations in shell 15 have abs(dE/E) median 2.4e-3, max 9.9e-3 (54 dithers, 2 retries). Tubes: median 1.3e-4, max 2.0e-4. See F7.

**For the main session to launch:**

| test | question it settles | command | footprint |
|---|---|---|---|
| T2 (both codes) | legacy vs production force error against the exact MGE+BH potential, by radius, including r < 5"; builds the tables T1 needs | `$W/launch.sh audit_t2 "bash $W/audit_turbo/orbit_potential/run_t2.sh"` | 1 core, < 1 GB, about 5–8 min (the legacy 640x64x64 table dominates) |
| T1 | are per-orbit histograms (LOSVD, PM, qgrid light) of the *same* orbits different beyond phase-sampling noise; per-orbit energy conservation in both codes | `$W/launch.sh audit_t1 "bash $W/audit_turbo/orbit_potential/run_t1.sh 32"` (after T2) | 64 single-core runs, 32 at a time, about 150 MB each (about 5 GB); analysis peak about 2 GB; about 20–40 min wall (estimate: production about 1 s per bundle measured, legacy 3–5× slower, inner shells slowest) |
| T3 | kinchi2 realisation scatter within each code against the between-code mean, on the best model (legacy ×3 seeds, production ×3 including the grid entry) and m06 (legacy seeds 4243 and 4244 at perturb 0), plus a production determinism control at seed 4242 | eight `launch.sh` lines in README.txt, using Gemini's `fix_interp/run_one_{legacy,v3}.py` at `--perturb 0` | per job 32 cores. Legacy about 1–1.5 h orbit integration, production about 20 min. One NNLS solve, about 15 min and about 60–75 GB. At most 2 concurrent. Total about 7–9 h |

**T1 design.** It is phase-locked, which run12 was not.
- `patch_audit.py` replaces SOLOUT's `rnd = ran1(1)` with a Weyl number of the dithered-orbit index plus `$AUDIT_PHASE_SHIFT`. The patch is identical in both codes.
- PSF sigmas are set to 0, so no deviates are drawn.
- At equal shift, the two codes therefore sample every dither at the same phase, and the only differences are the force field, the inherited tolerance, and the compiler flags.
- Per bundle it reports `code = L1(legacy, prod)` against `phase = L1(shift 0, shift 0.5)` within each code, plus a coherent-bias version that sums the differences over bundles before taking L1.
- Reading the result:
  - **PASS**: code/phase ≲ 1 in every shell, and coherent bias code/phase ≲ 1.
  - **FINDING**: a ratio ≫ 1 in any shell, especially E01/E03 (the IMBH sphere).
- Limit: 8 shells × 20 bundles × 2 families is about 2% of the library, one I2 slice per shell.
- **CORRECTED 2026-12-16 late (see §7).** The T1 "phase" baseline re-samples the *same* trajectory, so it measures only sampling noise. For chaotic orbits any perturbation decorrelates the trajectory, which makes code/phase ≫ 1 by construction, not ≈ 1 as first written here. The valid baseline is trajectory noise (T1x, §7). The discriminating statistics are:
  - the coherent-bias ratio, which is sensitive only to offsets larger than about (per-bundle noise)/√20;
  - the tube shells (regular orbits), where a ratio ≪ 1 is expected if the change is benign.
- T1 is a per-orbit sanity check. The kinchi2 question belongs to T3.
- **T3 additions:**
  - two more legacy seeds on m06 (4243 at `--perturb 0`, and 4244);
  - a **production determinism control**: seed 4242, `--perturb 0` on `orblib_012_002`, about 35 min. It must reproduce the grid kinchi2 553,257.75 to NNLS round-off (same 16/12 mild_graded layout). If it does not, nondeterminism is itself a finding.
- Run12 used the production binary. VERIFIED: the run12 `orblib_000_006` log (Dec 13 19:01, after the 12:55 build) prints the 5c684c2-only harmonic-core and stratified-test lines.

## 5. Findings, ranked by severity

| # | severity | finding | evidence | action |
|---|---|---|---|---|
| F1 | **MEDIUM (open)** | The library-level equivalence claim is under-powered and mis-framed. run12 does not compare paired realisations: the sampling phases of dithers 2–27 differ between codes, because legacy's LVM PSF and its retries consume `ran1`. Same-code realisation differences (0.8k–7.7k) are as large as d_kin (SD 638), so run12 cannot see a model-dependent code effect below about 1–2k. On m06, five independent production realisations average +3.4k above two legacy ones (Welch t ≈ 2.3 with an unreliable n = 2 legacy SD; t ≈ 1.3 with a common sigma): borderline. In a grid mixing 52 legacy and 132 production models, a per-model offset of this size is comparable to the top-5 spread (2.1k) | §3.4; values VERIFIED from `fix_interp/*/all_models.ecsv`, run12, models_cmp | run T3 first (at least 3 legacy seeds on m06 and on the best model, plus a production determinism control), then T1. Until then, the paper must not say "identical" or "no systematic"; "consistent within realisation noise of about 10³ in kinchi2" is supportable |
| F2 | MEDIUM (decision) | `qgrid_light_only: true` in production. The 132 production libraries store only the light moment, with no intrinsic velocity moments and no orbit-type cells. `read_orbit_intrinsic_moments` (orblib.py:3283) and its users (orblib.py:3723, plotter.py:2778) raise a clear ValueError (orblib.py:2681), so this fails loudly, not silently | config_turbo_v3.yaml; Fortran lines 2669–2690, 2934 | any β(r), intrinsic-rotation or decomposition figure for paper 1 needs the chosen model(s) re-integrated with `qgrid_light_only: false`, which is cheap for a few models |
| F3 | LOW (reproducibility) | The PSF Gaussian pool (lines 105–146) is per process and seeded at its first use. LVM histograms therefore depend on chunk layout, which breaks the per-orbit reproducibility legacy documents in its comments (lines 405–416). Statistically negligible: effective PSF sigma 1.000 ± 0.003", tails cut at about 4.5 sigma | §3.3; orblib.in shows psf 3 = LVM with sigma 1.0" | either draw from `ran1` per orbit again, or document it. Paper: no effect |
| F4 | LOW (claims) | TURBO_NOTES overstates several things: "zero-physics-compromise" (three non-exact changes, §1); "exact analytic sBH" (in production the sBH is MGE Gaussians inside the spline); "±1,302 legacy jitter" (one legacy pair on one model). Gemini Auditor C says legacy results depend on chunk count; that is wrong, because the reseed uses the global orbit index | §2b, §2d | correct the notes if they are cited; never quote "zero compromise" |
| F5 | LOW (build provenance) | The legacy Makefile flag `-ftree-loop-linear` cannot compile on the node's GCC 11.5 (no isl), so the "flag change" is a build fix. The exact flags of the Nov-5 legacy binary are not recorded. The production binary was built from the working tree 2.7 min before commit 5c684c2 | build.sh output; binary mtimes vs git log; `strings` shows GCC 11.5.0 in both | rebuild both from tagged commits for the paper's reproducibility statement |
| F6 | LOW (robustness) | Fused store (2380, 2407): not NaN-safe (a NaN position would index out of range; legacy dropped it). Reciprocal-multiply velocity binning can, with probability about 1e-16 per photon, give bin `nbins+1` for v one ulp below the upper edge, and for LVM (107 bins = h_bin_max) that writes into the next aperture's first bin. Expected well under 1 event per library | code reading | add `min(v1, bins1)` and a NaN guard if touched again |
| F7 | INFO (pre-existing, both codes) | The energy gate accepts orbits up to abs(dE/E) = 1% at RTOL = 1e-5. Production box orbits in shell 15 measured median 2.4e-3, max 9.9e-3. On failure, `real_integrator` restores `pos_t` but never copies it to `pos` (pre-existing; 0 failed orbits in production logs, 1 in legacy 005_003) | T1 smoke log; code reading line 698 | T1 measures the legacy distribution; tightening RTOL for boxes is a separate decision |
| F8 | INFO | Harmonic core vs `tp_accel` at r ≪ r_min: 1.7e-4 of the stellar force, 2e-12 of the total | T2 | none |

## 7. T1/T2 results (added 2026-12-16, late evening)

The main session ran T2 and T1 (job audit_t2c, exit 0). The legacy probe needed `ran1` seeded before `ip_setup`: legacy `ip_testaccuracy` calls `ran1(1)` unseeded and crashes on a write to a literal argument. The fix is in `probe_force.f90`, and the original is kept as `.orig`. Model `orblib_012_002`.
Raw outputs: `$W/audit_turbo/orbit_potential/t2/summary.txt`, `t1/summary.txt`, `t1/summary.json`. I added one check of my own, the signed energy drift and qgrid mean-radius shift: `t1/signed_check.py`, run on node-10.

### 7.1 T2: force error against the exact MGE+BH potential (VERIFIED, both codes)

| r [arcsec] | legacy err_tot | legacy err_star | legacy path-work err | production err_tot | production err_star | production path-work err |
|---|---|---|---|---|---|---|
| < 0.00316 | 0 (exact `dm_accel`) | 0 | — | 2e-12 | 1.7e-4 (core) | — |
| 0.00316–0.1 | 1.1e-4 | **4.4e3** (mean 2.9e3) | 7.1e-5 | 8e-16 | 4.2e-8 | 1.5e-7 (quadrature floor) |
| 0.1–5 | 2.2e-5 | **0.33** (mean 0.12) | 1.4e-5 | 1.1e-7 | 4.3e-7 | 4.9e-8 |
| 5–100 | 8.7e-5 | 1.0e-4 | 1.2e-4 (5–1e4) | 2.6e-7 | 3.5e-7 | 1.4e-7 (5–1e4) |
| 100–1e4 | 1.7e-4 | 1.7e-4 | ″ | 3.3e-7 | 3.3e-7 | ″ |

- Legacy tabulates the *total* force, including the IMBH. Its 1e-4 total error therefore becomes an error of **12% on average, up to 33%, of the stellar+sBH force at 0.1–5"**. That is the region where the extended mass sets precession inside the sphere of influence. With M_BH ≈ 1.65e4 Msun and sigma ≈ 20 km/s, r_infl ≈ 7". This revises §3.1: legacy's inner dynamics were not "negligibly" wrong. Rosette and precession rates of orbits inside about 5" carried errors of order 10%.
- Legacy's force field is also non-conservative at about 1e-4 per radial segment, against about 1e-7 in production. That is the mechanism behind legacy's roughly 2 energy-gate retries per box dither, and behind its larger energy errors in the outer shells (7.2).
- The production field is within 4e-7 of the exact potential everywhere outside r_min.

### 7.2 T1: same orbits, same phases, PSF off (VERIFIED)

Approximate shell radii are E01 ≈ 0.3", E03 ≈ 0.6", E06 ≈ 1.5", E10 ≈ 6", E15 ≈ 30", E20 ≈ 150", E25 ≈ 700", E30 ≈ 4000". They are spaced uniformly in log r over logrmin..logrmax = −0.5..3.7, so these values are only a rough guide.

- **Per-bundle code/phase median.**
  - Tubes: 1.1–8.4 (largest at E15–E25).
  - Boxes: 1.4–83 (E10 35, E15 83, E20 24).
  - qgrid boxes: 6–42.
- **Coherent bias over all shells** (TOTAL code/phase): LOSVD 12.3, PM 5.4, qgrid 10.3.
- **Signed energy drift**, (E_beg − E_end)/E_beg per accepted dither (`signed_check.py`):
  - Production drifts with a consistent sign: tubes are negative in 78–100% of dithers, with means between −1.5e-4 and −3e-3.
  - That is DOP853 truncation at RTOL 1e-5, and it is the same order as legacy in the inner shells (E01–E10).
  - In E20/E25, legacy tubes are sign-mixed (57–70% positive, means +3e-4 to +6.5e-4). Their p99 abs(dE/E) is 3.2e-3 and 7.9e-3, against production's 6.8e-4 and 1.2e-3. Legacy boxes in E20/E25 reach p99 8–9e-3, against production's 1e-3.
  - **The outer-shell energy errors are therefore dominated by legacy's non-conservative table, not by the integrator.**
- **qgrid mean-radius shift** (legacy − production, in units of the 40 radial cells):
  - at most 0.013 everywhere except box E10, which is −0.065 ± 0.007;
  - tubes E20/E25 are +0.003 to +0.004 ± 0.001.
  - These are statistically significant but small in mean radius, about 0.1–0.3% of a cell's log width ×40. The differences are mainly in the *shape* of the time-averaged distributions, not in a bulk radial shift.

### 7.3 Interpretation

1. **Some of the T1 excess is not a systematic at all.** The phase baseline keeps the trajectory fixed; it only re-samples it. Box orbits around a central mass in a triaxial potential are largely chaotic, and any perturbation (even ml × (1 + 1e-6), as in m06_ml_only) gives a different trajectory and a different 200-period time average. Box code/phase ≫ 1 is therefore *expected*, even if both codes were equally correct. T1 alone cannot tell how much of the box excess is chaos.
2. **There is a real, systematic per-orbit difference. Its signatures point at the legacy table, not at the production changes.**
   - (a) Regular orbits (tubes), which do not decorrelate under small perturbations, still show code/phase of 4–8 and coherent bias of about 19× in E15–E25.
   - (b) Exactly those shells show legacy's larger, sign-mixed energy errors, which match its non-conservative force field (T2 path-work error 1.2e-4 against 1.4e-7).
   - (c) The inner shells (E01–E06), where legacy's *stellar* force is wrong by about 10%, show only modest tube excess (1.1–2), consistent with BH-dominated, nearly Keplerian orbits whose histograms are insensitive to precession rate.
   - (d) The other candidates are excluded or one-signed by construction:
     - RNG and PSF are excluded: phase locked, PSF = 0.
     - `dither_rtol` inheritance can only tighten the tolerance, so at most it makes production *more* accurate.
     - Compiler flags are round-off level.
   - So the most economical reading is that **production is closer to the exact potential, and the per-orbit differences are mostly legacy's interpolation error** (energy non-conservation in the outer shells, wrong inner precession), plus chaos in the boxes. That is not yet proven: inheritance and the table are confounded in T1. T1x separates them.
3. **Implications for kinchi2.**
   - The per-orbit change is real, so legacy and production libraries are *not* realisations of the same model. The differences are smaller than intrinsic chaos for boxes, but systematic for tubes in the outer shells.
   - The d_kin of run12 (SD 638) and the m06 offset (+3.4k, borderline) are the library-level expression of this.
   - The physically better library is production. The concern is the **mixed grid**: the 52 legacy models (iterations 0–5) carry the table error, and their kinchi2 can be offset relative to the 132 production models by an amount T3 will measure (`t3_best_leg4242` against `t3_best_v4242` and further seeds).
   - If T3 shows an offset ≳ 1k at the best model, the clean fix is to **re-integrate the 52 legacy models with the production code**. That is about 52 × 8 CPU-h ≈ 420 CPU-h (about 7 h on 64 cores) plus NNLS (about 52 × 15 min, 3 concurrent, about 4–5 h). That decision belongs to the user. For paper 1, homogeneity argues for doing it regardless of T3's exact number.
   - The paper should describe the production potential as an improvement in accuracy, not as "identical to legacy".

### 7.4 Decisive follow-up, prepared, NOT launched: T1x

Scripts `build_hybrids.sh`, `setup_t1x.py`, `analyse_pairs.py`, `run_t1x.sh` are in `$W/audit_turbo/orbit_potential/`. They use the same orbit subset, phase lock and PSF-off setting as T1.

| variant | what it is | pairs it enables |
|---|---|---|
| `turbo_a098` | production, RTOL = ATOL 0.98e-5 | **NOISE_T** = turbo vs turbo_a098: trajectory (chaos) noise baseline for the production code |
| `legacy_a098` | legacy, RTOL 0.98e-5 | **NOISE_L**: same for legacy |
| `h1` | legacy integrator and histograms + **production potential** modules | **POT_Lint** = legacy vs h1 (table only); **INH_Tpot** = h1 vs turbo (inheritance + flags only) |
| `h2` | production integrator + **legacy potential** modules (the "deliberately degraded table") | **POT_Tint** = h2 vs turbo (table only); **INH_Lpot** = legacy vs h2 |

- **Interfaces.** Both orblib versions call only `ip_setup`/`ip_setup_bar`/`ip_accel`/`ip_potent`, plus `ip_stop` in production. All are public in both potential modules, so the hybrids are pure module swaps. `h1` uses the production table (`interpolgrid_v3`) and `h2` the legacy one, both built by T2.
- **Decision rule.**
  - (i) CODE/NOISE_T ≈ 1, per bundle and coherent, in the tube shells → no systematic beyond chaos.
  - (ii) POT ≈ CODE and INH ≈ NOISE → the difference is the legacy table, and production is the correct side.
  - (iii) INH ≫ NOISE → `dither_rtol` inheritance matters and needs its own error budget.
- **Command:** `$W/launch.sh audit_t1x "bash $W/audit_turbo/orbit_potential/run_t1x.sh 32"`.
- **Footprint.**
  - Builds: about 5 min, 1 core.
  - 64 single-core runs (4 variants × 2 families × 8 shells). Half use the legacy integrator, so expect about the same wall time as T1 (production about 1 s per bundle, legacy 3–5×), about 30–60 min on 32 cores, about 150 MB each, so about 5 GB.
  - Analysis loads 6 variants per tag, about 2 GB peak, about 10 min.
  - It needs T1's `legacy_s0.0_*` and `turbo_s0.0_*` runs and the T2 tables to stay in place.
- **Not built or tested by me.** It follows the coordinator's read-only instruction; `py_compile` and `bash -n` pass. The first likely failure point is `build_hybrids.sh`. If either hybrid fails to link, the log is `build_h*/build_orblib.log`.
- The ml-perturbation alternative to `a098` would need regenerated ICs. RTOL is the cleaner trajectory perturbation.

## 6. What I could not establish

- **Whether the code change shifts kinchi2 systematically per model** (F1). This needs T1 and T3; I ran neither in full (the node rules forbid long jobs from here).
- **The legacy half of T2.** Its 640x64x64 table build exceeds the 3-min limit for direct runs. The legacy radial error profile above is Gemini's (CLAIM); the legacy max/mean from production logs is VERIFIED.
- **Per-orbit energy conservation in legacy, and the full production distribution.** Neither code logs the energy error of accepted orbits; T1 adds that.
- **Byte-level identity of the production Fortran binary with commit 5c684c2.** It was built from the working tree; consistent strings and print statements only.
- **The compiler flags actually used for the Nov-5 legacy binary.** Not recorded.
- **Chunk-invariance of production results apart from the PSF pool.** Argued from code (per-orbit reseed with the global index; per-bundle reset of the step and tolerance); not tested by running two chunk layouts.
- **Out of layer, not checked:** `_fast_orblib.c` readers, NNLS, `mges.py` radmass at extreme q_intr (formula checked only), pool orchestration, and the 184-model ranking (another agent).
- **The interaction between `dither_rtol` inheritance and orbits whose dithers straddle a resonance.** This only ever tightens RTOL, so I classed it accuracy-monotone without testing per-dither variance.
