# 10 — A simple fast-star likelihood: boundness + accelerations in each grid model's potential (2026-12-20)

Question: can the seven Häberle+24 fast stars enter Paper 1 through a simple, analytic per-model term (no Keplerian
orbit fits as in Hénault-Brunet, Hayduk & Thompson, arXiv:2612.05975, "HB26"), evaluated in each grid model's own
potential? All numbers below are from local runs (\`uv run\`, < 4 min on 6 cores). Nothing was launched or committed.

Code: \`experiments/fitstat/imbh_diag/fast_star_lik/\`: \`fast_star_lik.py\` (module; drop-in \`fast_star_m2lnl\`),
\`test_fast_star_lik.py\` (10 analytic tests, all pass), \`run_validation.py\` -> \`results/validation.json\`.
It reuses \`paper1_grid_v3/fast_star_bounds.py\` (\`mge_triaxial_potential_avg\`; DYNAMITE Plummer softening a = 0.01";
tidal Φ(r_t = 2904") = 0) and \`fast_star_per_model.load_inputs\` (stellar MGE from the 372 plot bundle, both dark MGEs).

## Verdict

1. **The literal spec (P_bound indicator x Gaussian acceleration, z-prior = luminous MGE) gives a lower limit only.**
   The indicator P(|v| < v_esc) never penalises a large M_BH, and with a cored tracer a larger M_BH lets every star sit
   deeper along the line of sight, where the predicted acceleration is smaller. The −2 ln L keeps falling up to the
   1e5 edge. This is the selection effect: the curve is biased high, with no upper limit.
2. **The minimal fix is two lines of physics, both from HB26.** (i) Replace the indicator by the normalised velocity
   density of a bound population, f(v|r) = 1/(4/3 π v_esc³) for |v| < v_esc. This is HB26's own prior: constant phase-space
   density, their eq. B2 with p(e) ∝ e. (ii) Condition on the selection by dividing each star's likelihood by
   P(sel | R, model) = ∫dz p(z|R) (1 − v_cut²/v_esc²)^{3/2}, with v_cut = 2.4 mas/yr. With (i)+(ii) and the HB26 setup (point mass, their
   centre, ρ ∝ r^{−3/2}), the term reproduces HB26 (table below).
3. **The accelerations carry almost no M_BH information.** The acceleration term given boundness varies by ≤ 1 in
   −2 ln L across 1e4–6e4 in every cluster model. It reaches +5 in the pure point mass. This agrees with HB26's
   0.4–2.3σ detections.
4. **In the grid models' own potential the fast-star mass is lower and broader than HB26's.** The cluster contributes
   v_esc = 63 km/s (cored) or 76 km/s (compact) at 1". With the recommended configuration (df = uniform, selection on,
   cusp tracer γ = 1.5 around the IMBH, AvdM10 centre with σ = 0.5"), the results are:
   - cored: best 2.2e4, Δ = 2.71 interval [1.25e4, 5.8e4], posterior (p ∝ 1/M) 2.6e4 [1.7, 4.3]e4, 99% lower limit 1.2e4;
   - compact: best 1.85e4, [0.95e4, 5.5e4], posterior 2.2e4 [1.3, 3.9]e4, 99% lower limit 0.85e4.
   No IMBH (M = 100) is excluded by Δ = 1188 (compact) and 2609 (cored). Star A carries most of that exclusion.
5. **The answer depends on p(z|R), which is a modelling choice to report, not to hide.** A cored luminous tracer gives
   no upper limit. A cusp around the IMBH (γ = 1.5–1.75, or Häberle's Gaussian) gives a closed interval. A cored
   isotropic tracer around a point mass has f < 0 (doc 08), so the cusp is the physically consistent choice inside r_infl.

## Data and provenance

- Positions (E, N offsets from AvdM10), proper-motion accelerations (1e-3 mas/yr², 1σ, no correlations), v2D at 5.43 kpc,
  and MUSE v_LOS for E (+28.9 ± 2.7) and F (−0.3 ± 4.0) km/s. Source: HB26 Appendix A, Table A1 (arXiv HTML v1; no page
  numbers). The table states its numbers come from Häberle+24 (Nature 631, 285) Extended Data Table 1. Epoch t0 = 2012.0.
  The local \`context/Haeberle_fast_moving_stars_IMBH.md\` has only the caption of that table; its values are an image.
- Velocities are rescaled to 5.494 kpc (×1.0118) and accelerations are converted with 4.7405 d km/s per mas/yr.
  Masses scale as d³, so HB26 numbers correspond to ×1.036 here.
- Baseline stars: A, C, D, E, F (the Häberle+24 / HB26 robust set). B (70 ± 24 in α*, poor PSF) and G are variants.
- Differences from the Paper 1 star table (\`$W/dr4std/inference/fast_stars_goold26.ecsv\`, Goold+26 + oMEGACat II
  corrected PMs, also in the plot bundle): positions differ by ≤ 0.05" and v2D by ≤ 1.9 km/s. NIRSpec v_LOS exists
  for A–E. **E disagrees: NIRSpec +5.8 ± 6.8 vs MUSE +28.9 ± 2.7 (3.1σ).** Both are run as variants.

## Likelihood

Per star i, centre c, line-of-sight depth z ≥ 0 (everything is even in z):

L_i(c) = ∫ dz p(z | R_i) V_i(z) N(a_obs,i | −g(r) (x, y)/r, diag σ_a²) / S_i(c),   r = (R_i² + z²)^{1/2}

- V = P_bound (spec; v_z ~ N(v_LOS, err) if measured, else N(0, σ_Jeans(r)) from the model's isotropic Jeans σ, or
  2D-only), or V = f(v|r) convolved with the errors (\`df="uniform"\`; v_z marginal is then the sphere's own).
- g = |dΦ/dr| of the axis-averaged stars × ml + dark MGE (mscale, rscale) + Plummer IMBH. This is the same potential
  as \`fast_star_bounds\`, which is accurate to 0.03% (\`fast_star_axis_check.json\`).
- p(z|R): \`mge\` (stellar MGE, spherical shortcut), \`cusp\` (r^−γ), \`gauss\` (Häberle σ = 0.84"). The z grid has 300
  sinh-spaced nodes to 3000".
- S = 1 (no selection) or the selection normaliser above. It is floored at 1e-3, which binds only when v_esc < v_cut
  along the whole line of sight.
- The centre is shared by all stars: Σ_c w_c Π_i L_i(c) on a 21×21 grid (±3σ Gaussian, or flat ±2", or fixed).
- Output: −2 ln L total, plus per term (bound, acc_given_bound = joint − bound, acc_only, *_sel) and per star at the
  prior-mean centre. Acceleration terms are in χ² form (Gaussian constant dropped).

**Current Paper 1 use (read-only, astro-node-12):** \`run_grid_v3_pocomc.py --escape-soft\` adds the soft
ln P_bound from \`dynamite_analysis.escape_feasibility.EscapeFeasibility\`, wrapped by \`_TidalEscapeWrapper\`, to the GP
ln L. It uses the strict z = 0 geometry, which gives an upper bound on P (Φ((v_esc(R) − v)/σ), 3D where v_LOS exists),
all 12 Goold+26 stars, and an optional IMBH offset. \`fast_star_per_model.py\` adds z-marginal variants post hoc. No
accelerations and no selection term are used. **Drop-in:** \`fast_star_m2lnl(row)\`, where \`row\` has m_bh, mscale_sbh,
rscale_sbh, ml, q, p and family (\`cored\`/\`compact\`) and is the bundle's \`spec\` plus family. It takes ~1 s per model.

## (a) Grid v4 rows (best model per M_BH), Δ(−2 ln L) relative to the best row, MGE tracer, selection on

| M_BH | cored, spec (P_bound) | cored, df=uniform | compact, spec | compact, df=uniform |
|---|---|---|---|---|
| 100 | 2669 | 2635 | 1212 | 1202 |
| 1e4 | 31.0 | 16.1 | 10.8 | 7.4 |
| 1.4e4 | 17.1 | 5.8 | 9.2 | 5.0 |
| 2.2e4 / 2.0e4 | 8.5 | 1.9 | 5.0 | 2.5 |
| 3.6e4 | 3.0 | 0.5 | 0.0 | 0.0 |
| 5e4 | 0.0 | 0.0 | — | — |

acc_given_bound runs 13.3–14.2 (cored) and 13.0–13.6 (compact) from 1e4 to 5e4: flat. With the cusp tracer
(\`rec\`, M_BH scanned on each family's best no-IMBH background), Δ at 1.06e4 / 1.5e4 / 2.2e4 / 3.3e4 / 4.7e4 / 5.7e4
is 6.7 / 0.8 / 0.0 / 0.5 / 1.7 / 2.6 (cored) and 1.6 / 0.2 / 0.0 / 0.6 / 2.0 / 2.9 (compact).

## (b) Point-mass sanity (HB26 setup: centre (+0.05", +0.44") fixed, ρ ∝ r^−1.5, no cluster potential)

| configuration | posterior median [68%] | 99% lower | HB26 |
|---|---|---|---|
| df=uniform + selection | 3.8e4 [3.4, 4.7e4] | 3.25e4 | 4.5 [3.7, 5.7]e4, 3.2e4 (×1.036 here) |
| df=uniform, no selection | 6.05e4 [4.4, 8.4e4] | 3.4e4 | 6.2e4 unconditioned (their §III) |
| spec (indicator) + selection | 6.2e4 [4.4, 8.6e4] | 3.4e4 | — |
| df=uniform + selection, centre flat ±2" | 6.8e4 [5.4, 8.7e4] | 3.8e4 | centre fitted, U(±3") |

The lower limit and the size of the selection shift (+60% without conditioning, HB26: +38% on the data, 29% in mocks)
are reproduced. Our median is 18% below HB26's (after the ×1.036 distance scaling). They fit Keplerian orbits with a period cap and the velocity
direction, which we do not. With a free centre our posterior is broader than theirs.

## (c) Sensitivity (cored background, recommended configuration; posterior median [68%], 99% lower)

| variant | median [68%] | 99% lower | profile best, Δ = 2.71 range |
|---|---|---|---|
| recommended | 2.6e4 [1.7, 4.3] | 1.2e4 | 2.2e4 [1.25, 5.8]e4 |
| centre σ 0.25" / 1.0" | 2.2e4 / 3.5e4 | 1.15e4 / 1.25e4 | 1.85e4 / 3.3e4 (no upper at 1.0") |
| centre flat ±2" | 4.8e4 [2.5, 7.7] | 1.4e4 | no upper |
| centre HB26 fixed | 2.5e4 [2.0, 3.5] | 1.8e4 | [1.8, 3.8]e4 |
| tracer MGE (literal spec) | 5.6e4 [3.1, 8.4] | 1.6e4 | no upper |
| tracer cusp 1.75 / gauss | 2.4e4 / 2.0e4 | 1.2e4 / 1.1e4 | [1.2, 5.1]e4 / [1.2, 3.5]e4 |
| NIRSpec v_LOS (A–E) | 3.7e4 [2.5, 5.9] | 1.75e4 | [1.8, 8.4]e4 |
| all 7 stars | 2.1e4 [1.5, 3.3] | 1.1e4 | [1.2, 4.1]e4 |
| drop A / C / D / E / F | 2.2 / 2.4 / 2.7 / 3.2 / 3.4e4 | 1.05–1.28e4 | upper ends 4.9 / 5.8 / 6.5 / 9.2 / 10e4 |

The lower limit is robust to every variant (1.05–1.8e4). The upper end is set by the tracer cusp and the centre prior.
Dropping A removes 75% of the no-IMBH exclusion (2684 -> 700, spec). Dropping E or F opens the upper end, because they
have the tightest accelerations. With df=uniform, \`vz\` has no effect (the sphere fixes v_z). With the spec form, the
2D-only bound shifts the median by −1%.

## Selection effects

- **Spec form (P_bound indicator): affected.** The selection on v2D > 62 km/s is not in the likelihood, and the term prefers ever larger M_BH. With the MGE or cusp tracer its profile minimum is at ≥ 8.3e4,
  and with the MGE tracer its "posterior" median sits at 0.79–0.89 of the 1e5 edge. Only the Gaussian tracer closes it. Do not use it for a mass. As a constraint (lower limit), it is usable.
- **Minimal correction, implemented** (\`df="uniform"\`, \`v_cut=V_CUT\`): use a normalised bound-population velocity
  density and divide by the selected fraction of that population along the line of sight. Both are closed-form. This is
  exactly HB26's eq. 7 conditioning, written for our z-marginal instead of their orbit prior. It moves the cored median
  from 8.6e4 (uniform, no selection) to 5.6e4 (MGE tracer) and the point-mass median from 6.05e4 to 3.8e4.
- **What remains:** a constant phase-space density is HB26's assumption. The model's own Eddington f(E) from its ρ, ψ
  (TASKS.md fast-star item, 2026-11-24) is the natural next step. It needs a light cusp inside r_infl ≈ 13", or the cored
  MGE gives f < 0 (doc 08). Contaminants (0.0026 arcsec⁻²) are not in the term; the 1e-3 floor stands in for them.

## Recommendation for Paper 1

Report the fast-star mass per dark-mass prescription (cored and compact), with \`df="uniform"\`, selection on, and the
cusp tracer as the baseline. Show the MGE-tracer and centre-prior variants as the systematic range. Quote the lower
limit as the headline: 99% > 1.2e4 (cored), > 0.85e4 (compact). The upper end is model-dependent: 68% to 4.3e4 / 3.9e4.
The bulk term (doc 08) supplies the upper limit, M ≲ 6e4. Add \`fast_star_m2lnl\` post hoc to each grid row's −2 ln L.
It is independent of the GP temperature κ, because it is a calibrated likelihood.

## Not checked / caveats

- Spherical tracer shortcut, and isotropic Jeans σ for unknown v_z in the spec form. No anisotropy, contaminant
  mixture or binary orbital motion.
- The potential is axis-averaged (0.03%), and the IMBH is at the cluster centre: one shared centre for tracer, potential
  and IMBH. Offsets of the IMBH from the light centre are not modelled.
- Only the best row per M_BH and scans on the best no-IMBH backgrounds; not every Grid v4 row. Grid v3 rows are not in the
  local bundle; the v4 bundle carries the same parametrisation.
- Posterior numbers use p(M) ∝ 1/M on [5e3, 1e5] (HB26's prior range is [1e2, 1e5]). Edge effects are visible
  wherever the median exceeds ~5e4.
- The MUSE vs NIRSpec v_LOS conflict for E is unresolved.
- No node runs. The node files were read only.
