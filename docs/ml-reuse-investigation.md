# Reusing an orbit library across M/L (Υ): investigation

Started 2026-11-23. User: "it would be so nice to have a version that worked and could let us scan through M/L for
just the price of weight solving". `reuse_orblib_across_ml: False` in every production config since v4 because no
rescaling was found that kept the model non-negative, unbiased and the fit statistic intact.

## Why it matters now

The regrid of the 74 v4 models (per-star statistic) puts the best model at the edge of the explored Υ:
orblib_001_001 (Υ 2.965) is the only model with Υ < 3.05, and the three models that differ from it only in Υ give
Δ(−2lnL) = 0 / +2167 / +5202 at Υ = 2.965 / 3.065 / 3.165. A parabola through them has its minimum near
Υ ≈ 2.77, ~1700 below the current best. Every new Υ currently costs a full orbit library (~20 h on the loaded node).

## The physics is already exact; only the velocity binning is the problem

Multiplying every mass by k = Υ/Υ₀ (stars, IMBH, sBHs, halo) leaves the orbits unchanged and multiplies their
velocities by s = √k. The fork already does the parameter bookkeeping right: `AllModels.get_physical_parameter_table`
scales every dark mass by k = sf² for a reused library. So a reused library is not a Υ scan at fixed dark masses; it
is a *ray* (Υ, M_IMBH, M_sBH, halo) × k, every point of which is a valid model the GP can use through the
physical table. A pure Υ scan still needs libraries; a ray costs one weight solve per point.

What breaks is putting the stretched model onto the data's velocity cells. The fork has two model-side ways
(`kinematics.cdf_regrid_matrix`):

- `kind='spline'` (default): cubic-spline CDF regrid. Conserves mass, reproduces smooth second moments to 1e-4,
  **but gives negative cell masses** (mock: 14–18 negative cells of 6×40 for smooth components, ~370 of 24×40 for
  orbit-like narrow ones, at every s ≠ 1).
- `kind='linear'` (dynamite's former behaviour): non-negative, but assumes flat density inside each source cell, which
  **smears every histogram by ~dv²/6 per axis and lowers the χ² of rescaled models** (docstring: +3% variance at
  dv = 0.5σ for a 4% stretch).

## The proposal: stretch the data, not the model

Keep the library's cell masses as they are, on its native cells e. In the stretched model the same masses sit on
cells s·e (in km/s). Each star's row is the mass of its error kernel in each cell; integrate it over s·e instead of e
(equivalently: divide the star's velocity by s and its covariance by s², and use the native cells). Nothing is
interpolated on the model side, so the model stays exactly non-negative and unsmoothed.

Needed for comparisons across s (the rows carry no 1/(cell width) factor, and the fork reports each per-star set
relative to its expansion point, `stat_offset_free` = Q(h) − Q(h0)):

    A(s) = Q_s(h) + stat_exact(h0_s; rows_s) + 2 · N · d · ln s

with N the stars of the set, d its dimension (1 MUSE, 2 HST/Gaia), h0_s the expansion point for the stretched data
(the s = 1 h0 regridded to s·e; only the expansion point, so its form is second order after the one re-expansion).
At s ≈ 0.97 the Jacobian alone is ~8×10⁴ for ~1.4M star-dimensions: two orders of magnitude above the differences
we need, so getting it right is the test.

Other details:
- **Fixed star set.** The export drops stars with < 1e-3 of their kernel on the grid. Under a stretch that set would
  change with s; it must be frozen at s = 1 (keep the s = 1 stars at every s).
- **Sharpening** (`sharpen_matrix`, the h²/12 correction of the rows) is in cell units: the same S applies at every s.
- **Window.** The stretched model's window is ±s·41 km/s (HST); at s < 1 tail stars lose model support. The
  outlier floor is a density in cell units, so it shifts by ~N_floor · 2d ln s. Count both on the real data.
- **LVM** (χ² on mean velocities): (v_d/s − v_m)/(e/s) = (v_d − s v_m)/e, exact, no correction.
- **Escape constraint**: the potential scales by k, so v_esc by s; already through the physical masses.

## Results

All tests: `pytest experiments/fitstat/test_ml_stretch.py` (26 pass, 2026-11-23).

### Identities and normalization (exact; `test_ml_stretch.py` T1–T2)

- T1: production `precompute_design_matrix` (1D) and `precompute_design_matrix_2d` (2D, correlated and diagonal
  covariances) give rows(v/s, C/s²; e) = rows(v, C; s·e) to 1e-12 (2e-7 for the float32 2D output), s = 0.9–1.12.
- T2: the stretch formula with the Jacobian equals −2lnL computed by independent quadrature (1D quad, 2D dblquad) of
  the stretched flat-cell density; a known-answer Gaussian recovers its scale, and dropping or flipping the Jacobian
  misses it by > 0.02 in s (T2d).

### Mocks

- `ml_stretch_mock.py` (1D, fitted weights by EM, exact log-likelihood): smooth components — every method tracks
  the exact likelihood to ~15 over the Υ scan; orbit-like narrow components on coarse cells — *every* binned method,
  a fresh library included, bends 40–390 from exact (cell discretisation), and the unsharpened stretch bends more
  than the spline regrid (62 vs 36 at h = 5, converged at 4000 EM iterations). The spline regrid puts negative mass
  in 14–400 model cells at every s ≠ 1; the linear regrid bends 2–7× more than a fresh library. With sharpened rows
  the exact-log EM breaks (negative per-star probabilities): production linearises (Laplace), so the sharpened case is
  tested at fixed weights instead.
- `ml_stretch_alias.py` (one HST axis, 610k stars, the dump's errors — median 1.5 km/s against 7.2 km/s cells —
  fixed smooth model, sharpened rows as production): over s = 0.95–1.05 the stretch has detrended rms 10.0,
  peak-to-peak 35, trend +21 per 0.01 in s; a fresh library 5.6 / 19 / −29. Both recover the scale to 0.0025
  (exact 0.9775, truth 0.98); the curvature is ~94 per 0.01 in s, so either trend moves Υ by ~0.2%. Without
  sharpening both carry trends ~10× larger: sharpening is what makes binned Υ comparisons work at all. The stretch's
  noise does not shrink with N (9.6 at 150k stars): a few window-edge stars (±2.5 each) and fast precise tail stars
  (±0.3 each) whose cells move under the stretch. ~0.6% in Υ at HST scale (T3).

### Real data: stretched packs

- `c3_hst_terms.py build … stretch=S` (HST) and `ml_stretch_export.py` (Gaia, MUSE: the production notebook cells and
  writers, nothing refitted) build stretched star rows; `ml_stretch_pack.py` assembles the four replaced files and
  makes all three expansion points; `stretch_setup.sh` builds a private node copy.
- Parity: at s = 1 the Gaia and MUSE exports equal the production regrid input bit for bit (every array; md5 of
  the node files); HST rows equal production to 2e-6 of each row's maximum (laptop vs node float rounding at the
  1e-6 sparsification cut, 4267 of 610,822 stars; the s = 1 run uses the production HST file itself) (T4a, T5).
- Frozen star set: every stretched pack keeps exactly the s = 1 stars per aperture (610,822 HST, 64,539 Gaia,
  24,925 MUSE) (T4b, T6).
- Stars scale by 1/s: on the real Gaia and MUSE stars, row centroids of the stretched packs regress on the s = 1
  ones with slope 1/s to 4 decimals (median residual 0.000 Gaia, 0.002–0.009 km/s MUSE); per star for the Gaia stars
  whose kernel spans ≥ 2 cells (T6).
- Expansion point: the production h0 has a 1% uniform part; regridding it without undoing that costs a second 1%
  (+8.7k HST at s = 1.017). Undo, spline-CDF regrid (+106 HST, against +1683 for a linear CDF), clip, redo. The
  reference then costs the same at every s once the Jacobian is added — E0(s) + 2Nd ln s − E0(1):

  | Υ | s | HST (Jacobian) | Gaia (Jacobian) | MUSE (Jacobian) |
  |---|---|---|---|---|
  | 2.66 | 0.9472 | +780 (−132,611) | +7.5 (−14,012) | −14.5 (−2706) |
  | 2.76 | 0.9648 | +442 (−87,526) | +3.2 (−9248) | −8.5 (−1786) |
  | 2.86 | 0.9821 | +141 (−44,046) | +0.8 (−4654) | −3.2 (−899) |
  | 3.065 | 1.0167 | +106 (+40,524) | +4.7 (+4282) | −0.3 (+827) |
  | 3.165 | 1.0332 | +477 (+79,743) | +17.2 (+8426) | +2.9 (+1627) |

  Residuals are < 0.6% of the Jacobian: its sign and size are right on the real data. The HST residual grows
  ~(s−1)² (spline fidelity on 7.2 km/s cells); it enters only through the Laplace error (T7).
- The fork's h0-vs-data check (`_laplace_setup`: median correlation ≥ 0.9, no flip/transpose gain) passes for every
  pack (correlation ≥ 0.997).

### Node runs (set up 2026-11-24 00:25 UTC: all six `$W/stretch/NAME/` ready; solves wait for load < 176)

Per run, one job: `regrid_one.py CFG orblib_001_001/ml02.96 $W/stretch/NAME/result.npz && ml_stretch_exact.py CFG
orblib_001_001/ml02.96 …/result.npz …/exact.npz` (the exact check: one extra library read). Compare:
`ml_stretch_compare.py $W/stretch s1 ml3.065 ml3.165 ml2.86 ml2.76 ml2.66`.

Each: `stretch_setup.sh W NAME` then `regrid_one.py $W/stretch/NAME/config.yaml orblib_001_001/ml02.96 …/result.npz`
(regrid speed settings; ~1.5–4 h, ≤ ~70 GB, 16 MKL threads). Absolute comparison across s:

    A(s) − A(1) = ΣQ(s) − ΣQ(1) + Σ_sets [E0(s) + jac(s) − E0(1)] + χ²_LVM(s) − χ²_LVM(1)

1. `s1` (production files): must reproduce the regrid's orblib_001_001 per-set values (14,688.96) — identity.
2. `ml3.065`, `ml3.165`: free cross-check against orblib_000_000 (Υ 3.065, Δ = +2167) and orblib_001_000 (Υ 3.165,
   +5202), which share 001_001's other parameters; the stretched models' dark masses are 3.4% / 6.7% higher, so
   agreement to a few hundred is expected, a normalization error would show as tens of thousands.
3. `ml2.86`, `ml2.76`, `ml2.66`: the low-Υ ray (dark masses × 0.965 / 0.931 / 0.897).
4. Exact post-check: from each solve's weights, the model cell masses per aperture and the exact per-star
   −2lnL against each pack's rows (independent of h0 and of the Laplace expansion).
5. Gold standard (stage-3 slot): integrate orblib_001_001's potential with every mass × k (k ≈ 0.93) — the exact
   scaled copy; the stretched solve must match it far below the ~100 library noise.

### Outcome (2026-11-25): the gold standard fails, the stretch is not adopted

| vs s1 (Υ 2.965)                       | hst_pm | gaia_pm | veldist |  lvm | total |
|---------------------------------------|-------:|--------:|--------:|-----:|------:|
| stretch ml3.065 (integrated: +2167)   |  +2000 |    +311 |     +65 |  −43 | +2333 |
| stretch ml3.165 (integrated: +5202)   |  +5011 |    +906 |    +140 |  −74 | +5984 |
| stretch ml2.86                        |  −1019 |     −50 |     −61 |  +57 | −1073 |
| stretch ml2.76                        |   −834 |    +160 |    −116 | +122 |  −668 |
| **gold orblib_007_012 (Υ 2.760)**     |   −335 |    +117 |    −117 | +383 |   +47 |

The gold library (every mass × 0.93086, integrated by stage 3, solved privately with `gold_setup.sh`; its
kinchi2 14736.30 equals stage 3's own solve) differs from the stretched ml2.76 solve by 715, far above the ~100
library noise: HST by 499, LVM by 261, while veldist agrees to 1. The stretch also overstates the penalty at
high Υ (+8%, +15% against the integrated references). So the data-stretch mode is not implemented and
`reuse_orblib_across_ml` stays False.

Lead, not tested: the orbit library's velocity histograms span a fixed km/s range. Stretching the data by 1/s
(1.036 at ml2.76) pushes the fastest HST stars past that edge (+183 stars with p ≤ 0 at ml2.76, +69 at ml2.86),
while the gold library keeps them inside, so the two are not the same likelihood at the edge. Step 4 (exact
post-check) was inconclusive for the same reason: the p ≤ 0 stars are the Υ-sensitive ones.

### Follow-up (2026-12-05): the LVM part of the gold-standard gap is a pipeline bug, not the stretch

The LVM set (GaussHermite, number_GH 2, no hist settings in the config) takes DYNAMITE's data-derived default
histogram: hist_width = 2 max(|v| + 3 sigma), hist_bins = ceil(width / (0.1 min sigma)). ml_stretch_pack.py
divides LVM v, dv, sigma, dsigma by S, so the stretched run's LVM kinematics get width x 1/S with the same 107 bins:
ml2.76 112.879 (ml2.86 110.888) against the 108.907 the library was integrated with (infil/orblib.in, as in s1 and
gold). orblib.py rebuilds the model velocity axis from the kinematics' width/bins, not from the library, so the
model's LVM velocities are relabelled x 1/S too. The data stretch and the relabelling cancel: in every stretched run
LVM was evaluated as at s = 1 (no Υ response; its +122 at ml2.76 is only the weights moving). The gold's +383 is the
real LVM response, so ~261 of the 715 is this bug. veldist (168.38 / 23) and the PM sets (pack grids) keep the
library's histograms. Fix for any rerun: pin lvm hist_width 108.90702384848748, hist_center 0.0, hist_bins 107 in the
stretched configs.

HST (499 of the 715) still open. ml_stretch_stardiff.py (new: per-aperture absolute Laplace and exact values, per-star
-2 ln p, row centroids and edge distance, gold vs stretch) waits for the gold solve's model histograms:
jobs/gold_exact.sh -> stretch/gold/exact.npz (node-11 tmux gold_exact, started 2026-12-05 21:45, ~75 min). Then:
ml_stretch_stardiff.py $W/stretch/ml2.76 $W/stretch/gold $W/stretch/stardiff_276.npz

### Follow-up 2 (2026-12-05/06): HST gap = cell width + orbit-level library noise; gold solve is converged

- **Initial conditions and kinematic moments match.** Gold begin.dat equals s1's with v x S. Its potential is k x s1's: m_bh 18617 = 20000 k, and mscale-sbh = k. At fixed weights the per-aperture histogram means agree to ~1e-5 cells, and the variances differ only by the cell-width term (S^2-1)h^2/12.
- **Stretch error at fixed (gold) weights:** stretch - gold = HST -201, Gaia +11, MUSE -2.5. The HST part is a physical-cell-width (S h vs h) effect: core stars +496, the extreme 5% tail -724. HST stars are sharp relative to the cells (median error 1.5 km/s, cells 7.2 km/s); Gaia and MUSE are not, so they barely respond.
- **gold_evalw** (eval_weights.py, gold library, full objective) at gold weights vs the ml2.76 stretch weights:

| weights | hst_pm | gaia_pm | veldist | lvm | kin sum | mass term |
|---|---:|---:|---:|---:|---:|---:|
| gold (own solve) | 10659.3 | 1599.2 | 440.1 | 2037.7 | 14736.3 | 2.75e4 |
| stretch ml2.76 | 10468.4 | 1633.4 | 443.3 | 2051.2 | 14596.3 | 4.17e6 |

  The gold-weight row reproduces gold's own solve exactly. The stretch weights fit gold's kinematics 140 better only by violating gold's intrinsic-mass constraints by a factor of 150. Gold is converged, and the solve-level part of the gap is not a gold-solver problem.
- **Why the mass constraints differ: the "scaled copy" is not exact orbit by orbit.** Gold vs s1 orblib*_qgrid density_3D, per-orbit L1 difference as a fraction of the orbit's mass:

| family | median | 90% | 99% | max | orbit types changed |
|---|---:|---:|---:|---:|---:|
| tubes | 1.8% | 11% | 23% | 35% | 1010 / 15000 |
| boxes | 17% | 29% | 38% | 62% | 5763 / 15000 |

  Exact arithmetic would give identical orbits. Resolved by the roundoff tests below: saturated orbit-level chaos, with no deterministic non-scaling term visible. The weighted projected kinematics average it out; the tight mass constraints at foreign weights do not.
- **Consequence (conditional on the roundoff/chaos hypothesis):** at s != 1 any fresh library is one realisation of this orbit-level noise. The gold test compares the stretch against a different realisation, not against truth, so the 715 includes library-realisation noise that also affects the fresh-library Υ scan itself. The right acceptance bar is the realisation-to-realisation scatter of a fresh library at fixed Υ (two integrations of the same parameters differing only in roundoff), compared with the stretch-vs-gold difference after the LVM fix and the cell-width term.
- dr4mge_ml (reuse_orblib_across_ml True, the rejected model-hist rescaling) killed 2026-12-05 23:02 UTC.

- **Roundoff tests (2026-12-05, jobs/roundoff.sh and jobs/roundoff2.sh, $W/stretch/roundoff*, work/roundoff*_cmp.py).** 100 orbits per block were integrated with one binary (dynamite-ic-design orblib_new_mirror) in four variants:
  - A: s1's own inputs.
  - B: A with start positions x(1+1e-9).
  - C: gold's inputs.
  - D: s1 scaled by k = 1+1e-6 with the gold recipe (ml and m_bh x k in parameters_pot/lum.in; begin columns 6-8 and 11 x sqrt(k), column 10 / sqrt(k)).

  Per-orbit qgrid L1 against A:

| block | A vs stored s1 | C vs stored gold | A-B (1e-9) | A-D (k-1 = 1e-6) | A-C (gold, k = 0.931) |
|---|---:|---:|---:|---:|---:|
| tubes 7501-7600 (median / p90) | 0 / 0 | 0 / 0 | 5.7% / 19.1% | 5.9% / 19.4% | 5.7% / 19.3% |
| boxes 7501-7600 (median / p90) | 0 / 0 | 0 / 0 | 25.7% / 28.0% | - | 25.8% / 28.5% |
| boxes 1-100, unsaturated (median / p90) | 0 / 0 | 0 / 0 | 0.45% / 1.9% | 0.41% / 1.5% | 0.41% / 1.4% |
| tubes 1-100, regular (median / p90) | 0 / 0 | 0 / 0 | 0.22% / 0.61% | 0.21% / 0.71% | 0.21% / 0.59% |

  - Integration is bit-reproducible: the stored libraries are recovered exactly.
  - In both blocks, the full Υ rescaling changes the orbits no more than a 1e-9 nudge or a 1e-6 scaled copy does. That is saturated orbit-level chaos, and no deterministic term that grows with Δs is visible. The unsaturated boxes and the regular tubes (L1 ~0.2-0.4%, far below the ceiling) also give A-B = A-D = A-C. So a Υ rescaling of the library is numerically just another perturbation, at every sensitivity tested. Note also that gold's begin.dat positions already differ from s1's at ~1e-8 relative, from the regenerated start grid.
  - Seed replicas barely move trajectories: 007_008 seed4244 vs the original gives a per-orbit median L1 of 0.8% for tubes and 1.2% for boxes, against 1.8% and 17% for gold vs s1. So seed-pair noise estimates are a lower bound on library-realisation noise. logrp replicas change the trajectories and are the relevant scale.
- **What follows:**
  - The gold library is one chaotic realisation and the stretch reuses another (s1's). The gold-test gap therefore has to be compared with realisation-to-realisation scatter, not with ~100.
  - This is also the positive case for the stretch: it reuses one realisation across all Υ, so the Υ profile carries no library-realisation noise, while a fresh-library scan carries it at every point.
  - What remains of the stretch's own error is the deterministic cell-width term: HST -201 at Δs = -0.035, about linear in s. Its Υ bias still has to be set against the χ² curvature in s.
- **LVM fix confirmed:** stretch ml2.76_lvm minus gold is lvm +0.8 (was -261), hst -934, gaia +32, veldist +7, mass -594. These are raw sets: the stretch's Jacobian and h0 terms are not included, so they are not comparable with the 715. On the 715's own convention (relative to s1, Jacobian included), the LVM fix moves the total by +259, leaving a gap of ~456 (HST ~492). The fixed-weight cell-width term (-201) leaves ~290 HST for the solve-level remainder, which is to be compared with the replica scatter (jobs/replicas.sh, $W/noise/s1rep and goldrep). Open: the sign of the cell-width split (core +496, extreme tail -724) has not been derived analytically (agy review 2026-12-06).
- **Υ bias of the cell-width term (2026-12-06, rough):**
  - Inputs: the five stretch totals vs s1 (ml 2.76, 2.86, 2.965, 3.065, 3.165: -668, -1073, 0, +2333, +5984), fit as a quadratic in s = sqrt(Υ/2.965). Residuals are at most 21. The fit gives curvature c = 2.37e6 per s^2, with the minimum at s 0.9785 (Υ 2.839).
  - A linear error of slope 5.7e3 per unit s (|-201|/0.035) shifts the minimum by δs = 5.7e3/(2c) = 1.2e-3. That is δΥ/Υ = 0.24%, or δΥ = 0.007.
  - Statistical: the formal Δχ² = 1 width is σ_s = 1/sqrt(c) = 6.5e-4 (σ_Υ/Υ 0.13%), so the bias is ~1.9 formal σ. It is negligible next to library noise and the systematics in any quoted Υ error.
  - The bias is deterministic, so it can be calibrated out with the replica/gold points.
  - Caveats: these runs had a flat LVM response, so the true curvature is a bit larger and the bias a bit smaller. The slope comes from one point (s < 1); its behaviour at s > 1 is unmeasured.

- **Realisation-noise replicas (2026-12-07; jobs/replicas.sh + goldrep_fix.sh, $W/noise/{s1rep,goldrep}, work/replica_cmp.py).** s1 and gold re-integrated with every mass x (1+1e-6) (a fresh chaotic realisation, same physics), solved with regrid_one. Raw sets, replica minus original:

| pair | hst_pm | gaia_pm | veldist | lvm | kin | mass |
|---|---:|---:|---:|---:|---:|---:|
| s1rep - s1 | +100.6 | -6.6 | +2.6 | -5.0 | +91.6 | +194 |
| goldrep - gold | -227.2 | +32.7 | +1.4 | +5.3 | -187.8 | -281 |
| stretch ml2.76_lvm - gold | -934.2 | +31.9 | +7.4 | +0.8 | -894.1 | -594 |
| stretch ml2.76_lvm - goldrep | -707.0 | -0.9 | +6.0 | -4.5 | -706.4 | -313 |

  - Library-to-library HST scatter: rms of the two pairs 175 (per-library sigma ~124). Two samples only, so the scale is uncertain by a factor ~2.
  - The stretch-vs-gold HST difference moves by 227 just from swapping gold for its replica, and the whole Gaia difference (+32) is realisation noise (stretch - goldrep = -0.9).
  - Against the ~290 HST remainder after the cell-width term (convention sets, see above), the realisation scatter of a two-library difference (~175) gives ~1.7 sigma: consistent with noise at this level of statistics. Nothing in the gold test now requires a stretch error beyond the deterministic cell-width term.
  - A fresh-library Υ scan carries this ~124-per-library noise at every point; the stretch carries none across Υ (one realisation). Verdict: the stretch with LVM pinned is acceptable; correct the cell-width term (or its Υ bias, ~0.24%).
  - Pipeline note: retune rows perturbed by 1e-6 hit DYNAMITE's np.allclose parset lookup (rtol 1e-5) and resolve to the SOURCE row's orblib dir; fixed by a symlink + noise_finish.py.


## A-prime stretch ray (planned 2026-12-08)

One stretch ray of the noise-study library `noise/orblib_007_005_seed4243b/ml02.93` (library ml 2.9257507920265198),
the statistic of paper 1: exact per-star rows (all unsharpened: input pack `prod/input/NGC5139_perstar_xeast_us`,
config `config_dx.yaml`), DYNAMITE's re-expansion loop at `ridge_lambda 0`, `pm_laplace_reexpand 3` (= 4 passes, as
`config_r0.yaml`), LVM hist pinned (108.90702384848748 / 0.0 / 107), star set frozen at s = 1. NOT launched.

Points: the six existing sharpened stretched packs `$W/stretch/NAME/replace` are reused (stars frozen at s = 1, LVM
v/S, stretched expansion point, Jacobian). s is relative to the data, so the effective Upsilon on this library is
2.92575 s^2 (the old list was labelled against orblib_001_001's 2.965, so it spans 2.63-3.12, not 2.66-3.17; a point
at Upsilon 3.17 needs a new export, s = 1.0408, laptop `ml_stretch_export.py` + `c3_hst_terms.py`):

| pack | s | Upsilon (library x s^2) |
|---|---:|---:|
| s1 | 0.5807 | 0.987 | (inconsistent entry, see handover 01)
| ml2.66 | 0.9472 | 2.625 |
| ml2.76 | 0.9648 | 2.723 |
| ml2.86 | 0.9821 | 2.822 |
| ml3.065 | 1.0167 | 3.024 |
| ml3.165 | 1.0332 | 3.123 |

What exists: HST/Gaia/MUSE sharpened stretched rows and meta (node, all six s); unsharpened s = 1 files (node).
New (untested): `stretch_us_pack.py` (unsharpen the three star files by rows @ S^-1 with `proto/unsharpen_star_rows.py`;
HST round trip checked against the true us file at s = 1; E0 recomputed on the unsharpened rows, h0 and Jacobian
unchanged), `stretch_r0_setup.sh` (private input pack, config, library copy), `work/stretch_r0_<NAME>_job.sh`.
All node-side (numpy only for the pack step; no laptop compute). Sync `experiments/fitstat/{stretch_us_pack.py,
stretch_r0_setup.sh,ml_stretch_compare.py}` and `proto/unsharpen_star_rows.py` (not in the node repo checkout) first.

Commands (main session, one per point; the setup runs inside the job):

    ssh astro-node-11 '$W/launch.sh stretch_r0_NAME' < experiments/fitstat/work/stretch_r0_NAME_job.sh
    # NAME in s1 ml2.66 ml2.76 ml2.86 ml3.065 ml3.165

Each job: setup (~10 min, 2 threads, ~600 MB of private input files + a 30 GB library tree that is mostly symlinks),
`regrid_one.py` (4 passes with the working set: the HST-only us/ridge-0 run on this library took 5.9 h at 16 threads;
expect 6-9 h under load 180; <= ~70 GB), then `ml_stretch_exact.py` (one extra library read, ~20-75 min; per-aperture exact -2 ln L and
the p <= 0 star counts). Launch two or three at a time, not six: node load is ~183/192 cores (the core cap is soft;
memory, 1.1 TB free, binds last).

Afterwards, on the node:

    ML0=2.9257507920265198 $PY experiments/fitstat/ml_stretch_compare.py $W/stretch r0_s1 r0_ml2.66 r0_ml2.76 r0_ml2.86 r0_ml3.065 r0_ml3.165

(`ml_stretch_compare.py` is unchanged except for the ML0 label.) It forms A(s) - A(1) = sum_sets [Q(s) - Q(1) + E0(s) + jac(s) - E0(1)]
+ LVM chi2 difference from `result.npz` (final-pass Laplace statistic about the data h0) and `replace/stretch_meta.npz`,
then the exact block (exact(s) + jac(s) - exact(1), p <= 0 stars removed, with their change in count). The A(s)
at s = 1 needs no old result: it is the same solve with the unstretched us pack. Fit a quadratic in s as in
the cell-width section; add the deterministic cell-width correction (0.24% in Upsilon) separately.

Edge stars (rule proposed, to confirm): the production floors are already in cell units, i.e. fixed mass fractions, at
every s (re-expansion floor 1e-3 via `pm_laplace_reexpand_floor` default; the 1% uniform part of h0 is re-applied by
`stretch_h0` after the spline regrid), so no Laplace star has p <= 0 and the Laplace A(s) needs no star removal; the Jacobian
counts all frozen stars. The p <= 0 counts per set and s come from `exact.npz` (printed by the compare script).
If A_exact (without those stars) and the Laplace A(s) - A(1) disagree by more than the ~175 library scatter, use the
alternative: floor fixed in physical units, i.e. subtract 2 d ln s per floor-dominated star (N_floor from those counts).
Earlier counts on sharpened rows (orblib_001_001): +183 HST at ml2.76, +69 at ml2.86 relative to s = 1.


## Laplace slope bias and the power-transform fix (2026-12-08)

Six-point stretch ray (noise library orblib_007_005_seed4243b/ml02.93, ML0 2.92575, all-unsharpened rows, ridge 0) scored
two ways: the production quadratic (Laplace about the data expansion point h0) and the exact per-star -2 ln L at the same
weights. The two disagree on the M/L:

| weights | exact (+LVM) | Laplace (quad in h) | quad in sqrt(h) | quad in h^p, p = 0.44 / 0.60 / 0.45 (HST/Gaia/MUSE) |
|---|---|---|---|---|
| A' (4-pass re-expansion, r0_*) | 2.906 | 2.806 | 2.888 | (p calibrated here) |
| pure veldist (1 pass about h0, r0nx_*) | 2.919 | 2.803 | 2.894 | 2.920 |

Formal sigma(Ups) ~0.004 per curve.

Diagnosis (ml_stretch_stardiff.py, work/sd_analyse*.py): the exact - Laplace gap is diffuse (median +2.5 per HST aperture at
Ups 2.625, -0.85 at 3.123, over 1406 apertures), not a few tail stars or the p <= 0 floor (+-1 star), and roughly linear in
(s - 1). It is the dropped third-order Taylor term of -2 sum ln(M h) about h0: the exact likelihood is skewed (steep when a
model empties occupied cells, shallow when it overfills), the quadratic is symmetric, and the models misfit the data by many
sigma, so h - h0 is not noise-sized; a systematic narrowing/widening with Ups makes the cubic term coherent across
apertures and linear in s, which tilts the curve. More stars do not help (curvature and bias both scale with N).

Fix (work/pt_test2.py): keep the veldist product (Lt, g, h0) and take the quadratic in w = h^p - h0^p instead of h
(J = h0^(1-p)/p, second-order term g * (1/p)(1/p - 1) h0^(1-2p) w^2). The zero crossing in p is the same at every Ups and
on both weight sets: HST 0.43-0.45, Gaia 0.60-0.61, MUSE 0.45-0.47. Interpretation: for a Poisson cell the cubic term
vanishes at p = 1/3 (Wilson-Hilferty); per-star error smearing across cells symmetrises the likelihood and moves the best p
towards 1 (HST/MUSE sharp relative to the cells, Gaia broad). log h fails (near-empty cells).

Open: (1) derive p from the data alone (cancel the cubic term at h0 along the stretch direction dh0/dln s, or per
aperture), so it can ship with the product; (2) score-only vs fitting in h^p (iterated QP); (3) a second library.

### Second library: power-p correction transfers (2026-12-09)
Same 6-point r0nx stretch ray (single-pass Laplace about the data h0, ridge 0, LVM pinned) on library 008
(noise/orblib_007_008_seed4243/ml02.93; jobs stretch_r0nx008_*, setup stretch/diag/stretch_r0nx_setup_lib.sh), scored with
stretch/diag/pt_test3.py (pt_test2 with p = 0.44/0.60/0.45 in the list; outputs stretch/diag/pt3_*.txt). Per estimator, a
quadratic in s through the 6 points (s1 = 0), Ups = 2.92575 s_min^2; exact = no-floor exact + LVM; h^p = exact - gap(p),
p fixed from the 005 A' test (HST 0.44, Gaia 0.60, MUSE 0.45), NOT refitted:
| Ups_min | exact | Laplace (production) | quad in h^p (0.44/0.60/0.45) | quad in sqrt(h) |
|---|---|---|---|---|
| library 005 (reproduces the 12-08 result) | 2.919 | 2.803 | 2.917 | 2.894 |
| library 008 | 2.858 | 2.738 | 2.855 | 2.832 |
Formal sigma(Ups) ~0.004 in each. The Laplace bias is the same on both libraries (-0.116 / -0.120), and the fixed-p
quadratic removes it on the library it was not tuned on (residual -0.003, < 1 sigma). Max residuals of the quadratic in s:
exact/h^p 140-200 (single p<=0 star switches), Laplace 26.

### IMBH pair under the same scores (2026-12-09, stretch/diag/pt3_imbh_005_008.txt)
Delta(005 - 008) at s = 1, each library at its own pure-veldist weights (r0nx_s1, r0nx008_s1), apertures without p<=0 stars:
| set | exact | Laplace (quad in h) | quad in h^p (0.44 / 0.60 / 0.45) |
|---|---|---|---|
| HST | +148.2 | -591.9 | +110.8 |
| Gaia | -126.0 | -153.2 | -130.0 |
| MUSE | -14.7 | -28.2 | -15.3 |
| sum | +7.5 | -773.3 | -34.5 |
The production Laplace statistic biases the IMBH Delta by ~ -780 (it prefers the 1e4 IMBH model by ~770 where the exact
likelihood is indifferent); the fixed-p quadratic leaves -42 (below the ~175 library scatter). The result.npz Laplace HST
difference (-613) agrees with the quad-in-h column. Caveat: all-unsharpened rows (config_dx); production uses sharpened rows.

### Sharpened rows: IMBH pair (2026-12-09, stretch/diag/pt3sh_imbh_005_008.txt)
Production solves (sharpened, ridge 0.03, reexpand 1; noise/orblib_007_00X_seed4243*/result.npz), exact.npz by
ml_stretch_exact.py, Delta(005 - 008), apertures without p<=0 stars: HST 1235 of 1384 (149 dropped: sharpened rows give
p<=0 stars at these weights), Gaia 141/149, MUSE 165/166.
| set | exact | Laplace (h) | h^p (0.44/0.60/0.45) | HST p = 0.40 |
|---|---|---|---|---|
| HST | +511.9 | -221.7 | +355.2 | +486.6 |
| Gaia | -16.6 | -57.8 | -21.9 | -21.9 |
| MUSE | -4.9 | -21.7 | -7.8 | -7.8 |
| sum | +490.4 | -301.2 | +325.5 | +456.9 |
With sharpened rows the Laplace bias of the IMBH Delta is again ~ -790, but the HST zero crossing moves from ~0.44 to
~0.41: the unsharpened-calibrated p leaves -165. p must be calibrated with the row type used in production.

### Sharpened rows: M/L ray (2026-12-09, stretch/diag/pt3sh_ml*.txt)
Production-config sharpened stretch solves on orblib_001_001/ml02.96 (stretch/{s1,ml2.76,ml2.86,ml3.065,ml3.165}; ml2.66 was
never solved). The sharpened "exact" totals jump with p<=0 star switches (HST +183 ... -63 stars), so the truth is a hybrid:
Laplace total + gap(p=1) on the apertures without p<=0 stars (Laplace elsewhere). The hybrid reproduces the full exact on the
unsharpened rays (005: 2.923 vs 2.919; 008: 2.862 vs 2.858).
| Ups_min | Laplace | exact (hybrid) | h^p 0.44/0.60/0.45 | h^p HST 0.40 |
|---|---|---|---|---|
| sharpened, orblib_001_001 | 2.839 | 2.957 | 2.929 | 2.945 |
| unsharpened, 005 (hybrid) | 2.803 | 2.923 | 2.921 | 2.942 |
| unsharpened, 008 (hybrid) | 2.738 | 2.862 | 2.860 | 2.881 |
=> sharpened rows need a smaller HST power (~0.40 or below; IMBH zero crossing ~0.41), unsharpened 0.44. The Laplace bias
(-0.118) is the same for both row types. Calibrate p with the production row type.
