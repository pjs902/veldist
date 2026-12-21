# 17 — Hybrid central likelihood: veldist chi2 outside, one per-star likelihood in the IMBH region (2026-12-21)

Code: `experiments/fitstat/imbh_diag/hybrid/` = `$W/dr4std/imbh_diag/hybrid/` (same files). Nothing launched, nothing
existing modified, nothing committed. Selection follows doc 16 (adopted at the coordinator's request).

## 0. Selection and bad measurements (revised 2026-12-21, user decision: keep all 7 fast stars)

- **Cut:** Häberle+24 astrometric quality cuts only ("qa": nused >= 20, baseline >= 20 yr, rejected < 15%,
  PM error < 0.194 mas/yr, chi2x,y < 10). There is no magnitude limit: Häberle+24 state none for the search, and
  their Besançon range 16 <= F606W <= 24 would drop star D (F606W = 24.14, measured). There is no CMD or
  membership cut either; field stars go into the field mixture. The cut is position plus quality only. All 7
  stars pass (asserted).
  This replaces HQ & qa & F814W < 20 (§1 below), which kept none of the 7.
- **Selection model (assumption):** qa efficiency does not depend on velocity for *real* stars at fixed magnitude
  and position. Evidence:
  - Doc 16 below 60 km/s: qa slope -0.08 ± 0.03 per 10 km/s at F814W < 20, attributed there to blended faint
    stars, so not clean.
  - Häberle+24 ran no injection or completeness test of qa versus velocity. They checked the 7 stars individually
    (QFIT, radial excess, neighbour flux, multi-epoch images, single-filter refits) and compared catalogue depth.
  The assumption is therefore not independently tested. The measured-fast excess of failures and outliers is
  assigned to bad measurements, as below.
- **Per-star bad-measurement rates** (`calibrate_fbad.py`, `fbad_calib.json`). The rates are fitted on qa stars
  at R = 30-60", where no IMBH tail is expected; 40,000 stars are drawn from about 58k. The model there:
  - The cluster is one Gaussian per sub-annulus.
  - The field is the doc-11 PM Gaussian.
  - Two quality-dependent bad classes, with rates from a softmax in z:
    - error underestimation: the kernel is convolved with σ_infl = 6.2 km/s;
    - catastrophic: N(0, σ_cat² + S), with σ_cat = 44.8 km/s.
  - z = log max chi2, log o606, log(1 - QFIT606), log rx606, log PM error, F606W.

  Fit results: mean rates are 0.33 (inflation) and 0.0020 (catastrophic); 81 catastrophic stars are expected
  against 129 observed above 60 km/s, which also include field stars. In the pack, inflation enters the per-star
  kernel K_s = (1 - f_i) K(S) + f_i K(S + σ_i² I), which is still linear in h. The catastrophic rate enters C_s.
  The global-rate scan is kept as a sensitivity: `--fbad model,model*0.3,model*3,0.01,0.03`.
- **New pack `central_prod7_qa.npz`** (measured):
  - 5,645 stars in the 7 apertures (652-954 each); none lacks F606W.
  - Stars faster than 50/60/70/80 km/s: 257 / 34 / 12 / 5. 5 stars are off the ±82.8 grid and go to the open
    border cells.
  - 9.1 expected field stars and 8.0 expected catastrophic stars (sum of f_cat). The median f_cat of the stars
    faster than 60 km/s is 5e-4.
  - Häberle stars:

    | Star | F606W | f_cat | f_infl |
    |---|---|---|---|
    | A | 23.37 | 0.0000 | 1.00 |
    | B | 22.35 | 0.0088 | 0.22 |
    | C | 23.46 | 0.0009 | 0.98 |
    | D | 24.14 | 0.0000 | 1.00 |
    | E | 20.04 | 0.0000 | 0.00 |
    | F | 21.34 | 0.0000 | 0.00 |
    | G | 20.89 | 0.0000 | 0.03 |

  The calibrated model therefore treats the fast stars as real or field stars, not as bad measurements.
  Field stars are fast in the cluster frame (mean (-69, -83) km/s), so the field normalisation (a shortcut,
  scaled from doc 11) now matters more. Check it with the sensitivity runs.
- **Sensitivity sets:** `selected` (all 7 in) versus `minus_haeberle` (the 7 removed by hand; this selects on
  velocity, so it is a diagnostic only).
- **Calibration caveats:**
  - Transferring the metric-to-rate map from 30-60" to the crowded centre assumes the metrics capture crowding.
  - The cluster at 30-60" is modelled as one Gaussian, so real non-Gaussian wings can leak into the bad classes.
  - The catastrophic class is a single Gaussian, so its far tail may be too light.

## 1. Objective (original design; selection superseded by §0)

One convex problem in the orbit weights w (w >= 0, sum w = M_tot, as production):

    J(w) = 0.5 chi2_bulk(w) + 0.5 sum_j d_j w_j^2 + f_c(w)
    f_c(w) = sum_a N_a (L_a(w)/Lobs_a - 1 + ln Lobs_a) - sum_s ln q_s(w),    q_s = m_s . w + C_s

- **chi2_bulk, d, simplex:** the production MF-WSEQP problem (dynamite-prod, the Grid v3 config), unchanged, except
  that the central apertures' kinematic rows are removed (their observed values and errors are set to 0, so the
  production code drops them). Their projected-mass (SB) rows stay. d (pearson_kl_mrad ridge) is computed once
  from the bulk-only column norms and then held fixed.
- **Model side:** m_s = K_s^T P_a. P_a holds the model's own orbit histograms on the central aperture's DYNAMITE grid.
  K_s is star s's unsharpened error kernel integrated over each cell, so no DF or isotropy assumption enters.
  L_a = 1^T P_a w.
- **Mixture:** C_s = Lobs_a h^2 [eps_a f_field(v_s) + f_bad g_bad(v_s)] / (1 - eps_a - f_bad) > 0. Field: the
  doc-11 PM Gaussian, with eps_a = expected field count / N_a. Bad measurements: an isotropic N(0, 60^2 + Sigma_s)
  with a global rate f_bad. This is how doc 16 says to handle v > 60 km/s. A constant floor is deliberately not
  used, because its density at 100 km/s exceeds the cluster's and it would absorb the tail.
- **Extended, not conditional.** Profiling a free per-aperture completeness out of the extended likelihood gives
  exactly the conditional (shape) likelihood. The conditional term N_a ln L_a is concave in w, so the problem
  stops being convex and loses the certificate. Fixing kappa_a = N_a / Lobs_a keeps it convex. The extra
  information is a Poisson pull on L_a/Lobs_a with sigma ~ 1/sqrt(N_a) = 6% for about 300 stars per aperture,
  which is weaker than the 2% SB row already present. The two forms differ by N_a[(x-1) - ln x] ~ 0.05-0.2 per
  aperture at the 2% level, and both are reported (`m2lnL_ext`, `m2lnL_shape`).
- **Selection efficiency:** HQ & qa & F814W < 20 has constant eps below 60 km/s (doc 16), so eps cancels and no eps(v)
  term is used. The hook would be a per-cell factor on P_a. Above 60 km/s, f_bad carries the uncertainty, and
  results are reported over f_bad in {0.003, 0.01, 0.03}.
- **Häberle stars:** **none of the 7 pass HQ & qa & F814W < 20** (measured: `central_prod7.json`,
  `haeberle_selected = ""`). They enter only in the `plus_haeberle` sensitivity run, which adds them by hand and
  therefore selects on velocity. Their per-star -2 ln q is reported in both runs.
- **Accelerations** are not in the weight solve. They depend on the potential, not on w (up to the LOS position
  distribution), so add the doc-10 acceleration term post hoc per model. It is cheap and consistent, and doc 10
  shows it adds little.

## 2. Solver (`hybrid_solve.py`)

Sequential QP on top of the production engine:
1. At w_k, replace -ln q_s by 0.5 (m_s.w/q_k - (2 - C_s/q_k))^2. Its gradient and Hessian are exact.
2. Replace the linear term N_a L_a/Lobs_a by 0.5 (sqrt(N_a)(L_a - L_a,k + Lobs_a)/Lobs_a)^2. Its gradient is exact
   and it adds curvature N_a/Lobs^2. A linear term cannot be expressed as rows, and this adds one row per aperture.
3. Append these N + n_ap rows to the production problem, solve with MF-WSEQP (certified QP), then run an exact line
   search on J. J_bulk is quadratic along the segment, so it needs only one extra matvec.
4. Truncate the rows. `libmf_hybrid.so` = production `_mf_nnls.cpp` #included unchanged, plus
   `mf_truncate_asym_rows` and a central-aperture-only PM loader.

A fixed point is a KKT point of J. **Certificate:** the Frank-Wolfe gap over the simplex,
2(g.w - M_tot min g) >= 2(J - J*), in -2 ln L units. The stopping rule is gap <= 0.05, the same tolerance as the
exact-LL solver. Convergence is linear (factor ~4 per iteration on the toy) because of the extra curvature in step 2.

## 3. Verified

- `test_hybrid_toy.py` (node, ENV_mkl): Newton rows reproduce grad f_c to 1e-10. The SQP optimum matches a direct
  SLSQP solve of the exact J: -2 ln L = 217.8712171910 both, |Delta| < 1e-12. The FW bound holds at every iterate,
  and J decreases monotonically. The gap goes 9.6 -> 1.4 -> 0.36 -> 0.087 -> 0.021 in 4 iterations.
- `libmf_hybrid.so` builds in 28 s. The central PM loader matches an independent Python parse of
  `out_fin1/.../orblib_000_003` (first 40 orbits, 7 apertures): max |diff| = 0.
- `central_prod7.npz`: 2,098 selected stars in the 7 apertures (237-347 per aperture), 5 at > 60 km/s, 2 off the
  +-82.8 grid (scored in the open border cells), 3.4 expected field stars, and kernels summing to 1 (asserted).

**Not verified:** MfBackend on a real library (it needs more than 3 min and probably more than 32 GB). Importing
`dynamite` alone took more than 175 s on the loaded node-10, so the backend construction, row dropping, ridge
reuse and QP-solve path have never been run. These are statically checked only: the private _mf_nnls helpers and
constants exist with the signatures used. QP wall time is unmeasured.

## 4. First test and launch

Engine smoke (old strict pack, node 12): passed. For fin1, M_BH 100 vs 4.5e4:

| | M_BH = 100 | M_BH = 4.5e4 |
|---|---|---|
| S_hyb | 31340.31 | 32698.77 |
| bulk chi2 | 10804 | 12017 |
| central -2 ln L | 20536 | 20682 |
| FW gap | 0.024 | 0.048 |
| expected > 60 km/s | 2.6 | 31.2 |

Gaps converged in 4-6 iterations; 5 stars above 60 km/s were observed. That pack is selection-biased by
construction. Outputs are in `out/`.

Cheap test = the Test-2 libraries (4 families x M_BH {100, 1.5e4, 3e4, 4.5e4}), which already contain the 7
central production apertures (`--layout prod7`, 23x23, ±82.8 km/s). `central_core23_qa.npz` (the core_tail
`hst_core` set, ±147.6 km/s) is ready for libraries integrated with that set. It has the same 5,645 stars in 23 bins (141-281 each), and 1 star is off the ±147.6 grid.

    # optional: rebuild calibration + pack (already done; ~6 min, 8 cores, <16 GB)
    printf '%s\n' "bash $W/dr4std/imbh_diag/hybrid/run_hybrid.sh pack"   | ssh astro-node-1X "$W/launch.sh imbh_hybrid_pack"
    printf '%s\n' "bash $W/dr4std/imbh_diag/hybrid/run_hybrid.sh test2"  | ssh astro-node-1X "$W/launch.sh imbh_hybrid_qa_test2"
    printf '%s\n' "bash $W/dr4std/imbh_diag/hybrid/run_hybrid.sh sens 1" | ssh astro-node-1X "$W/launch.sh imbh_hybrid_qa_sens1"

Cost:
- The qa pack has 5,652 central rows instead of 2,105, which adds about 2 GB for the dense central block and
  about 3 GB for the appended rows per process.
- Estimate about 40 GB per process, 16 threads, 4 processes in parallel: about 160 GB and 64 cores.
- test2: 16 SQPs at about 5 QPs each.
- sens: 4 libraries x 10 SQPs.
- Wall time from the smoke run is not logged separately; expect test2 to take ~2-4 h and sens ~6-10 h.

Read `out_qa/summary.txt` or `out_qa_sens/summary.txt` (`read_hybrid.py OUTDIR PACK`); the columns are as
before.

## 5. Caveats

- f_bad is a global constant. Doc 16 asks for a rate calibrated from quality metrics (chi2, o, PM error); that is
  not built yet, and the f_bad scan stands in for it.
- The field density is scaled from the doc-11 all-magnitude value by the selected fraction (shortcut).
- F814W < 20 is a magnitude cut, contrary to the earlier "no magnitude cuts" rule. It was adopted from doc 16 on
  the coordinator's instruction, and only the per-star central set uses it.
- Central MUSE LOS and Gaia apertures overlapping the region stay chi2 (not checked).
