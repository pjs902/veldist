# Star-row accuracy and solver diagnostics (2026-12-07 to 2026-12-09; M1-M6 12-07, M7-M10 12-08/12-09)

Read-only measurements on the real IMBH pair (cache_005_s4243b / cache_008_s4243, at their unsharpened optima
dx_005_c / dx_008_c). Scripts: experiments/fitstat/work/diag_rows.py (M1, M2), diag_cg.py (M3),
diag_richardson.py (M4), diag_order.py (M5); logs on node-11 in proto/diag/.

## M1: resolution of the real library (sigma in cells, h = 7.2 km/s for HST)
| set | per-orbit width (median, model-mass weighted) | model mass in orbits < 1 cell | per-aperture mixture width |
|---|---|---|---|
| HST | 1.6 | 31% | 1.9-2.6 |
| Gaia | 1.2 | 57% | 1.1-1.9 |
| MUSE | 1.7 | 16% | 1.7-2.3 |
Star rows are linear in w, so the mixture width is what the rows see. Flat rows make the fitted model h^2/6 too narrow
in variance (fitstat.sharpen_matrix docstring): ~1.6% in sigma for HST, ~2x that for Gaia.

## M2: where sharpened rows go negative
At w0: 99 HST stars (3.0-3.6 sigma from the aperture mean), 10 Gaia (3-4 sigma), 0 MUSE; the uniform-weight
fallback stars sit at 3.5-7.7 sigma. ps/pu = 1.02 in the core, 0.96 at 2-3 sigma, 0.81 at 3-4 sigma. No dependence on
star error (no "over-correction of bright stars").

## M4/M5: row error on the real library (Richardson in the cell width: h, 2h, 3h by merging cells)
- Flat rows converge as h^2 (D3/D2 = 2.6-2.7 in the core, expected 2.67), so their Richardson estimate is reliable.
  Per-star error: -2.4% (core), +3.5% (2-3 sigma), +15% (3-4 sigma). F bias per library HST ~ -4000.
  Delta F bias (005 - 008): HST -754 (R<30": -76, R>=30": -679), MUSE -14, Gaia +0.4.
  These are biases of the rows AT FIXED (fitted) weights; with 45k free weights the fit absorbs part of them, so the
  bias of the OPTIMISED Delta F is not measured by this (bounded only one-sidedly per library). For scale: the measured
  unsharpened IMBH Delta was -9 (total), -199 (R<30"), +190 (R>=30"). The 489 excluded stars (some p or T <= 0) are
  the tail stars, so the tails are not in these sums.
- Sharpened rows: ~20x smaller per-star error in the core (~0.1%), but NOT in their asymptotic regime at 2h/3h
  (D3/D2 = 4.4 core, 1.2-1.3 at 2-3 sigma, negative in tails; at 2h the mixture is only ~1.1 cells wide). So the
  h/2h extrapolation cannot certify them: their Delta F bias is +35 (vs T_sharp) to -200 (vs T_flat) for HST overall,
  +2.5 to -10 inside 30". A true check needs a finer (h/2) library for one model.

## M4b: is the flat-row Delta bias an M/L effect? (matched-M/L pair, mechanism)
Matched-M/L pair m10_ml288 - m32_ml288 (DYNAMITE weights): HST flat Delta F bias -1020 (R<30" -79, R>=30" -942),
sharp +25 (+2.0 / +23.0); MUSE flat -15.7, sharp +0.2; Gaia flat -50, sharp -1.9. So matching M/L does NOT remove it.
Per aperture (rich_aperture.py): in both pairs library A's model is ~1.1% narrower in sigma^2 in the median aperture,
and the per-aperture flat bias difference tracks N_a * d(1/sigma_a^2) (corr -0.43 / -0.54); the fitted slope
reproduces the outer total (-683 vs -738; -952 vs -968). Mechanism: flat F ~ F_true + c * sum_a N_a (h/sigma_a)^2, so a
1% difference in fitted model width across the outer apertures moves Delta F by several hundred. Sharpened rows have
the same lever ~20-40x weaker.

## M6: what makes F stiff (diag_quad.py)
Intrinsic rows (16000, targets b = 100) have |A_r| from 2e4 (q05) to 1.9e12 (q95), max 1.3e14; residuals at w0 are
0.01-0.3 on 100 -> effectively hard equality constraints with coefficients spread over 10 decades. GH-type rows
(set0-3): |A_r| ~ 1e3-6e4. This is the stiffness the diagonal preconditioner cannot see.
Also: the mm10 solve's barrier, started cold after L-BFGS (F 18457567 at 18 min), is at F 18457658 after 524 min:
the cold barrier start discards the L-BFGS solution.


## M3: why the barrier CG stalls
Quadratic rows: 18042 x 45000 (16000 intrinsic, 1406 HST GH-type, 166 + 321 + 149 others). eig(2 A A') up to 3.3e28,
1505 eigenvalues above 1e-6 of max. Hessian diagonal on the support: quadratic part median 1e12 (to 2e16), star part
median 1.4e7. Diagonal-PCG at mu 40: rz/rz0 1e-4 after 30 its, 4e-8 after 400 (1.2 s/it); at mu 4 it plateaus at
~2e-6 (6e-6 at 100, 2.1e-6 at 200). Woodbury (diag + exact A'A) gives negative / growing rz at both mu: float64
cannot hold the 1e28 / 1e7 range. So the quadratic rows cannot be handled inside a penalty Hessian.

## M7: intrinsic rows as exact equalities (diag_eq.py; decision 2026-12-08: treat them as equalities)
Unit-normalised (equality rows are scale-free, which removes the 10-decade spread): C is 16000 x 45000, 18.6% dense.
eig(C C') 1.0e-7 .. 818 (cond ~8e9), numerically full rank (0 eigenvalues below 1e-10 x max, 73 below 1e-8).
sum(w) = T is implied by the rows (1 lies in their row space to 4e-8), so the sum constraint must NOT be added
(it would make C rank-deficient). LP feasibility (min |C w - d|_1, w >= 0): (pending).
Consequence: the intrinsic chi^2 leaves F, so F and Delta F are a different statistic from all earlier numbers
(including the -9/-199/+190 IMBH Delta); apply identically to every library.

Solver (direct_exact.barrier_eq): infeasible-start log-barrier Newton, constraint preconditioner
P = D^-1 - D^-1 C' S^-1 C D^-1 with S = C D^-1 C' Jacobi-scaled before a dense Cholesky, one refinement pass.
Found while testing: the centring test lam2/2 < tol (also in barrier_newton) is not scale-free; the self-concordant
decrement is lam2/mu. With the unscaled test every small mu "centres" after one tiny step, so barrier_newton's
n*mu "certificates" were not valid. Toy (eq_toy.py, rigorous dual bound s.w - T min(0, min s) from a least-squares
lambda): n/m = 60/15, 60/15, 200/50 certified to 1e-8 (= n mu); 200/120 and 500/300 to 1e-5 / 4e-5 (absolute, F ~ 1e3).
Intrinsic chi^2 at the soft L-BFGS solution dx_005_c: ~36700 over 16000 rows (~1.5 sigma per row), so making them
exact is not a small change to F.

## M8: why the first equality solve on 005 stalled (diag_eqproj.py, diag_eqrhs.py)
Run eq005b (floor 1e-4 T/n, mu0 1000/n): PCG rz/rz0 1.1 and 7.8 after 300 its, 10 min per Newton step, no progress.
- Not the projection: at the warm start S (Jacobi-scaled) has cond 9e13 (floor 1e-4; 1e10 at floor 1e-2) and only
  ~4000-6400 orbits have D^-1 within 1e-3/1e-6 of max, yet the projector is accurate (|C Pv| / |C D^-1 v| 1e-12 single,
  1e-15 with one refinement), symmetric to 1e-12-1e-14 and positive; PCG on a random rhs reaches 1e-5 in 40 its.
- The rhs: 94% of G = g - mu/w (D^-1 norm: 275.3 of 275.7) lies in range(C'), i.e. is absorbed by the multipliers;
  the null-space part is 16. Projecting that residual every iteration leaves round-off of the big part as "signal":
  plain PCG stalls at 1e-4 and drifts off the constraints (|C d|/|d| 8e-7). With the residual update
  r <- r - C' S^-1 C D^-1 r (Gould, Hribar & Nocedal 2001) PCG reaches 1.4e-11 at 70 its, 5e-14 at 100, |C d|/|d| 4e-15.
  First Newton step: decrement/2 = 5.7e3 x mu (far from centred), step to the boundary 0.29.
- With the residual update (eq005c): PCG 35-44 its to 1e-6 per Newton step (~2.7 min/step), and the toy suite is now
  certified to 1e-8 for all five sizes (the 200/120 and 500/300 cases that reached only 1e-5 before also pass). But the
  accepted step is a ~ 1e-6 and the infeasibility (9.6e-3) does not move: the feasibility-restoring part d0 is ~1e6
  times too long for w >= 0.
- d0 (diag_eqd0.py): the Euclidean minimum-norm correction to C w = d from the warm start has |d0|_1 = 4.1 T, max
  step 7.6e-7 (floor 1e-4) to 6.4e-4 (floor 0.1); the D-metric one |d0|_1 = 5-9 T, independent of mu. Any feasible
  w (w >= 0, sum T) is within 2T of w0 in L1, so exact equality lies along the ill-conditioned directions of C
  (cond(CC') ~ 8e9) far from the soft optimum. Whether a w >= 0 with C w = d exists at all is the LP (still running).

## M9: feasibility of C w = d, w >= 0 (diag_eq.py LP, diag_eqfeas.py)
- NNLS (L-BFGS-B on 0.5|Cw - d|^2 in unit-row units, from the soft optimum; 7 x 500 its): |Cw-d|/|d| 9.6e-3 ->
  6.48e-3 -> 6.386e-3 (plateau), support 8193 -> 4648, sum w 1.00028. In the original sigma units that point is far
  worse (rms 420 sigma, max 1.3e4) than the soft optimum (rms 1.5): the unit-row metric trades the high-|A_r| rows.
  A plateau is suggestive of infeasibility but not proof (cond 8e9).
- LP (HiGHS default, with the sum row): hit its 2 h limit, no answer. LP IPM (no crossover, 8 h limit, with a dual
  infeasibility certificate d.y > 0, C'y <= 0): running.
- LP IPM result (2400 s, 48 its): min sum|C w - d| = 0.052470 (unit-row units), primal 5.24695e-2 / dual 5.24695e-2
  (agree to 1e-7), dual residual 2e-13 -> the dual bound certifies INFEASIBILITY: no w >= 0 satisfies C w = d.
  Minimum L1 violation = 0.34% of |d|_1 = 15.49 (within DYNAMITE's 1% errors, but not zero).
- Decision 2026-12-08: equalities dropped (user); intrinsic rows stay quadratic penalties as in DYNAMITE.

## M10: h/1.96 HST library certifies the rows (hf45b / hf45_008, diag_fine.py, 2026-12-09)
Libraries 005 and 008 rebuilt with the HST velocity grid at 45x45 instead of 23x23 (same seed and orbits: intrinsic rows
identical; Gaia/MUSE grids unchanged). At the fixed coarse optima dx_00X_c, per star (proto/diag/fine_005_008.npz, log
logs/diagfine.log): coarse flat/sharp p (pf, ps, from rich_005_008.npz) and fine flat/sharp p (pF, pS, scaled by r^2,
r = 45/23). Truth: T_ff = pF + (pF - pf)/(r^2 - 1) (flat rows converge as h^2, M4); cross-check T_ss = pS + (pS - ps)/(r^4 - 1).
A constant per-star scale error cancels in Delta F (same r in both libraries). Same caveat as M4: biases of the rows at fixed
weights, not of the optimised Delta F.

HST Delta F(005 - 008) bias vs T_ff, 610327 stars with every p, T > 0 (495 tail stars excluded):
| rows | all | R<30" | R>=30" |
|---|---|---|---|
| flat, h (unsharpened) | -460.8 | -64.9 | -395.9 |
| flat, h/1.96 | -133.5 | -19.3 | -114.2 |
| **sharpened, h (production)** | **+80.6** | **+0.7** | **+80.0** |
| sharpened, h/1.96 | -35.4 | +0.3 | -35.7 |
| M4 truth Tf (h/2h, flat) | +289.9 | +10.7 | +279.2 |
| M4 truth Ts (h/2h, sharp) | +53.7 | -1.9 | +55.6 |
| T_ss - T_ff (truth spread) | -49.1 | +0.5 | -49.5 |

- Production sharpened rows: Delta bias +0.7 inside 30" (the IMBH region) and +80 outside (+130 against T_ss); the
  truth itself is uncertain by ~50 outside 30". Outside, it is a core effect (dist < 2 sigma: +126 in [0,1), -40 in [1,2)),
  not the tails ([2,4): -7).
- Flat rows: -461, not M4's -754. M4's h/2h truth was itself off by +290 (at 2h the mixture is ~1 cell wide, outside the
  asymptotic regime); -461 - 290 = -751 reproduces M4. Likewise M4's sharp +35 = +81 - 54. Inside 30" M4 was right
  (flat -76 vs -65 here).
- M4's per-library absolute biases (-4173 / -3629) do not reconcile with the fine library either
  (F_fine - F_coarse - 2N ln r^2 = -1440 / -1780 over all stars); only Delta F is certified here.
- Bookkeeping: summed over all stars with p > 0 the script gives coarse flat -27.2 / fine flat +324.6, vs +9.1 / +345.7 from
  direct_exact eval (which handles 32 fallback stars and p <= 0 stars its own way); the 495 excluded stars carry +121 (coarse
  flat) of Delta. Fallback stars were not set aside here.
- Gaia = inf in the hf45 sharp evals: 8 Gaia stars with p <= 0 at dx_c, only 2 in fb_imbh; Gaia grid unrefined, not a hf45 result.
  The hf45 "us" evals had MUSE sharpened (config_dx swaps only HST/Gaia), so their MUSE/total are not all-unsharpened.
