# 15 — HB26 with a self-consistent DF in the total potential (2026-12-20)

Question: what would a proper treatment of the cluster potential do to the Hénault-Brunet+26 (arXiv:2612.05975, "HB26")
IMBH mass (4.5 +1.2/−0.7 e4, 99% lower limit 3.2e4 at 5.43 kpc; ×1.036 = 4.66e4 / 3.3e4 at 5.494 kpc)? Doc 13 bracketed it
between HB26's step prior (bound to the IMBH alone) and our uniform-to-total-v_esc prior. This doc replaces both by an
isotropic Eddington f(E) of the tracer in the total potential. All numbers are from local runs (`uv run`, 16 s on 6 cores).
Nothing was committed.

Code: `experiments/fitstat/imbh_diag/fast_star_lik/`. `fast_star_lik.py` gains `df="eddington"` and `tracer="cusp_mge"`
(existing options unchanged). `run_eddington.py` writes `results/eddington.json`. `test_fast_star_lik.py` has 3 new tests (13/13 pass).

## Method

- **Potential.** Φ_total = Plummer IMBH (a = 0.01") + stellar MGE × ml + dark MGE, axis-averaged as in doc 10. The backgrounds are
  the best no-IMBH Grid v4 rows of doc 10: cored (ml 2.18, mscale 2.6, rscale 1.8) and CMC-5e3 compact (ml 2.15, mscale 6.5,
  rscale 1.0). The point-mass runs use the IMBH alone with Ψ = 0 at infinity. Cluster runs truncate at Φ(r_t = 2904").
- **Tracer.** `cusp_mge`: n(r) = ν_MGE(r) (1 + (r_b/r)^γ). This is an r^−γ cusp inside r_b and the luminous MGE outside, with
  r_b = G M_BH / σ_c², where σ_c is the cluster-only isotropic Jeans σ at 10" (17.9 km/s cored, 26.9 compact). So r_b = 20" (cored) or
  8.9" (compact) at 4e4. Point mass: n ∝ r^−γ everywhere.
- **DF.** Eddington, second-derivative form, d²n/dΨ² piecewise constant between the 700 radial nodes with exact √ integrals,
  derivatives in (ln Ψ, ln n). f < 0 is clipped to 0 and the clipped fraction is reported.
  Then p(v | r) = f(Ψ − v²/2) / n_rec(r), with n_rec = 4π∫ f √(2(Ψ−ε)) dε, so it is normalised exactly.
- **Likelihood.** Per star, ∫dz n(r) p(v_obs | r), with p as a density per d²v_⊥. v_2D is convolved with its error (48 GL nodes),
  and v_z is marginalised over the DF, or convolved with v_LOS where measured. Accelerations are as in doc 10. The selection
  normaliser is the DF fraction with true v_2D > 62 km/s (at 5.43 kpc), z-averaged with the same n.
  HB26 centre (+0.05", +0.44") fixed. Stars A, C, D, E, F, with MUSE v_LOS for E and F. Prior p(M) ∝ 1/M on [5e3, 1e5], 25 nodes.
- **Tests.** (1) Kepler + γ = 1.5 gives a constant f to 1% (HB26 eq. B2), n_rec = n to 1% at 0.03–10", and the selected fraction
  equals (1 − v_cut²/v_esc²)^{3/2}. (2) Cluster only (Gaussian MGE, no IMBH): Eddington σ(r) = isotropic Jeans σ to 1% at 0.1–5",
  with f ≥ 0. (3) The point-mass Eddington −2 ln L equals `df="uniform"` to 0.2 at 4e4 and 6e4.

## Results (5.494 kpc, M_BH in 1e4 M_sun; shifts relative to (ii) = point_edd_g1.5)

| variant | median | 68% | 99% LL | Δ median | Δ 99% LL | f<0 at 4e4 |
|---|---|---|---|---|---|---|
| point_uniform_g1.5 | 3.75 | [3.37, 4.70] | 3.24 | -1% | -1% | — |
| point_edd_g1.5 | 3.78 | [3.39, 4.74] | 3.25 | 0% | 0% | 0.0% |
| point_edd_g1.75 | 3.84 | [3.43, 4.77] | 3.26 | 2% | 0% | 0.0% |
| point_edd_g1.5_nirspecE | 3.73 | [3.38, 4.63] | 3.25 | -1% | -0% | 0.0% |
| cored_uniform_cusp1.5 | 2.45 | [1.97, 3.47] | 1.72 | -35% | -47% | — |
| cored_edd_g1.5 | 3.35 | [2.67, 4.35] | 2.06 | -11% | -37% | 0.0% |
| cored_edd_g1.75 | 3.48 | [2.77, 4.44] | 2.11 | -8% | -35% | 0.0% |
| cored_edd_g1.5_rb0.3 | 2.92 | [2.37, 4.02] | 1.94 | -23% | -40% | 0.0% |
| cored_edd_g0.5 | 3.01 | [2.43, 4.51] | 1.95 | -20% | -40% | 35.5% |
| cored_edd_mge | 3.10 | [2.36, 5.78] | 1.93 | -18% | -41% | 66.8% |
| cored_edd_g1.5_nirspecE | 3.11 | [2.56, 4.06] | 2.02 | -18% | -38% | 0.0% |
| compact_uniform_cusp1.5 | 2.15 | [1.66, 3.17] | 1.38 | -43% | -58% | — |
| compact_edd_g1.5 | 2.77 | [2.08, 4.04] | 1.58 | -27% | -52% | 1.1% |
| compact_edd_g1.75 | 2.82 | [2.09, 4.03] | 1.57 | -25% | -52% | 1.9% |
| compact_edd_g1.5_nirspecE | 2.71 | [2.04, 3.91] | 1.58 | -28% | -52% | 1.1% |

- **(ii) Validation.** With the cluster removed, the Eddington DF reproduces the step prior exactly (3.78e4 vs 3.75e4; LL 3.25e4 both).
  The remaining offset from HB26 (4.66e4; −19% median, LL −2%) is the one in doc 10: P cap, free centre and orbit priors. It is not the DF.
- **(i)/(iii) Proper cluster potential.** The cored cluster gives **3.35e4 [2.67, 4.35], 99% > 2.06e4 (−11% median, −37% LL)**.
  The CMC compact cluster gives **2.77e4 [2.08, 4.04], 99% > 1.58e4 (−27%, −52%)**. The lower limit moves much more than the
  median, because the floor is set by F and E, the near-escape stars, and these become plausible IMBH-unbound passers once
  f continues past E_K = 0. Doc 13's uniform bracket (2.45e4 cored) overshoots: the true f falls with E, so stars far below
  v_esc are not penalised the same way.
- **(v) γ.** The effect is small: 1.75 vs 1.5 changes it by +1–4%. The cusp extent matters more. With r_b × 0.3 (cusp inside 6") the cored
  result drops to 2.92e4 (−23%). Cored tracers (γ = 0.5, or the plain MGE) have 36–67% of f(E) < 0 around the IMBH. Clipping
  makes them unphysical, so they are not results (listed only to show this).
- **(iv) NIRSpec E** (+5.8 ± 6.8 instead of MUSE +28.9): −1 to −7% on the median, LL unchanged.
- **Transfer to HB26.** Applying the fractional shifts multiplicatively to their 4.66e4 / 3.3e4 gives ≈ 4.1e4, 99% > 2.1e4 (cored)
  and ≈ 3.4e4, 99% > 1.6e4 (compact). This is inferred: it assumes the shift is independent of their period cap and free centre.

## Not checked

- Anisotropy (HB26 test β ≈ 0.3). Mass segregation of the fast-star tracer vs the luminous profile. A free or marginalised centre.
- Whether r_b = G M/σ_c² is the right cusp extent. This is the largest systematic here (−11% to −23% cored).
- Backgrounds are the doc-10 no-IMBH rows (ml 2.18/2.15), not refits at each M_BH, and not the ml ≈ 2.45 named in the request.
- No mocks drawn from this DF, so calibration is not tested. f is clipped where 1–2% of nodes in the compact model are < 0 (|f| < 2e-7 f_max).
- Stars > 5σ unbound along the whole line of sight get a 1e-300 floor rather than a graded tail. This only matters at Δ(−2 ln L) ≳ 400.
