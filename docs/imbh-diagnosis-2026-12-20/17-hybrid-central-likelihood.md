# 17 — Hybrid central likelihood: veldist chi2 outside, one per-star likelihood in the IMBH region (2026-12-21)

Code: `experiments/fitstat/imbh_diag/hybrid/` = `$W/dr4std/imbh_diag/hybrid/` (same files). Nothing launched, nothing
existing modified, nothing committed. Selection follows doc 16 (adopted at the coordinator's request).

## 1. Objective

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

Cheap first test = the Test-2 libraries (4 families x M_BH {100, 1.5e4, 3e4, 4.5e4}). They already contain the 7
central production apertures, so the per-star region = those apertures (`--layout prod7`, 23x23, +-82.8 km/s).
A and C lie beyond 82.8 km/s and only see the border cells. That is a resolution limit of this test, which
`--layout core23` removes once libraries with the core_tail `hst_core` set exist (doc 11; same code, rebuild the pack).

    printf '%s\n' "bash $W/dr4std/imbh_diag/hybrid/run_hybrid.sh smoke" | ssh astro-node-1X "$W/launch.sh imbh_hybrid_smoke"
    printf '%s\n' "bash $W/dr4std/imbh_diag/hybrid/run_hybrid.sh test2" | ssh astro-node-1X "$W/launch.sh imbh_hybrid_test2"
    printf '%s\n' "bash $W/dr4std/imbh_diag/hybrid/run_hybrid.sh sens 1" | ssh astro-node-1X "$W/launch.sh imbh_hybrid_sens1"

Cost (estimates, not measured): per library, a production-size load (~35 GB, Test-2 node memory log) plus
~5-8 production QP solves.
- smoke: 2 x 16 threads, <= 80 GB, ~0.5-1 h.
- test2: 16 libraries, 4 x 16 threads, <= 160 GB, ~2-4 h.
- sens: 4 x 16 threads, 6 SQPs each, ~3-6 h.

Read: `out*/summary.txt` (`read_hybrid.py`). Per library and run it lists S_hybrid = chi2_kin(bulk) + (-2 ln L_c),
dS against M_BH = 100 in the same family, the split, -2 ln L_c at the production weights, the Test-2 pure-chi2
kinchi2, the FW gap and iterations, and expected vs observed counts at > 60/70 km/s. Per-run JSON and logs are in
`out*/fin*_row*.{json,log}`, and the solved weights in `*.w.npy`. Check the smoke logs first: the `[load]` line,
`fw_gap` falling, `qp_ok` true.

## 5. Caveats

- f_bad is a global constant. Doc 16 asks for a rate calibrated from quality metrics (chi2, o, PM error); that is
  not built yet, and the f_bad scan stands in for it.
- The field density is scaled from the doc-11 all-magnitude value by the selected fraction (shortcut).
- F814W < 20 is a magnitude cut, contrary to the earlier "no magnitude cuts" rule. It was adopted from doc 16 on
  the coordinator's instruction, and only the per-star central set uses it.
- Central MUSE LOS and Gaia apertures overlapping the region stay chi2 (not checked).
