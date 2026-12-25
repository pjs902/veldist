# 13 — Methodology review: Hénault-Brunet, Hayduk & Thompson (arXiv:2612.05975v1, "HB26") (2026-12-20)

Read in full from the arXiv HTML v1 (all sections, Tables 1–3, A1, C1, Appendices A–D). HTML has no page numbers, so locators are
section / equation / table numbers. "Verified" = stated in HB26 or computed here; "inferred" = our reasoning, not tested.
Our numbers come from doc 10 (`experiments/fitstat/imbh_diag/fast_star_lik/results/validation.json`). The arithmetic in §2 is a
few lines in the REPL; it was not run as a script and is not saved. Nothing was committed.

## 1. What the model is (verified)

- **Potential: pure Keplerian point mass.** §II.1 treats each star as a test particle on a bound Keplerian orbit around one IMBH and
  neglects all other mass. The justification is r_inf = GM/σ0² ≈ 0.35 pc at 3.2e4 (σ0 = 20 km/s), at least 5x the stars' 3D
  distances (0.023–0.069 pc). §IV.1 adds that the cluster potential is "taken as constant" near the IMBH, and the conclusions
  defer an explicit cluster potential to future work.
- **Likelihood (eqs 1–6).** Positions (σ_pos = 0.5 mas, isotropic; in practice fixed at the measured values, §II.4).
  Proper motions and PM accelerations are Gaussian with diagonal covariance (ρ_i = 0 because H24 report no correlations, eq. 3).
  The LOS velocity is used for E (+28.9 ± 2.7) and F (−0.3 ± 4.0), MUSE, relative to v_sys = 232.78 ± 0.21 (eq. 5).
- **Priors (Table 1).** P ~ U(10, 5e5) yr. p(e) ∝ e on [0, 0.99). Isotropic orientation and uniform mean anomaly. Appendix B (eq. B2)
  shows this equals a constant phase-space density over Kepler-bound orbits, an isotropic ρ ∝ r^−3/2 cusp. Generalisations:
  p(P) ∝ P^((3−2γ)/3) for ρ ∝ r^−γ and p(e) ∝ e(1−e²)^−β. The P cap (a ≈ 1.1 pc ≈ 2 r_inf) is justified as the point
  "beyond which the mass of the cluster can no longer be neglected". M ∝ 1/M on [1e2, 1e5]. ϖ ~ N(0.1842, 0.0017) mas
  (5.43 kpc). The centre is U(±3") about AvdM10.
- **Selection (eq. 7–8).** Each star's 6D prior is divided by P_F(M, ϖ), the fraction of the prior population with v_2D > 62 km/s.
  P_F comes from 2e8 prior draws, rescaled in M by the k^(1/3) homology. The cut is applied to true speeds, with no errors.
- **Computation.** A 2-stage grid in (M, Δα, Δδ) with 3-node Gauss–Hermite in ϖ. Each star is a (z, v_z) adaptive cubature,
  with 3x3 Gauss–Hermite over its PM. SIR draws are taken for the orbits. Octofitter + Pigeons (parallel tempering) is the
  cross-check, and it is unreliable for star E near the e = 0.99 edge.
- **Mocks (§III.4).** Truths are drawn from the baseline posterior, and stars from the **same Keplerian bound population**
  (isotropic, or β ≈ +0.3), kept if v_2D > 62 and no acceleration exceeds 3σ. A third set is "real geometry + new noise".

## 2. Does ignoring the cluster potential matter?

**(a) Forces on the observed arc: no (verified from our enclosed-mass tables, interpolation inferred).** The stars sit at
r_3D ≈ 0.9–2.6" (0.023–0.068 pc at 5.494 kpc). The cluster mass inside 2.6" is ≪ 1e3 Msun for Option A (dark 26 Msun inside 5",
doc 09) and ≈ 1e3 Msun for the CMC-5e3 cusp (3.5e3 inside 5", M ∝ r² between 5" and 10"; doc 09). Grid v3 kin-only gives a
total T(<2") ≈ 560 Msun (doc 03). So g_cl/g_BH ≲ 2–3% at F and ≲ 0.5% at A, C, D. That is ≪ σ_acc. The tidal term is smaller
still. HB26 are right here, and Vincent's "gradient is what matters" argument holds for the arc.
**But** the Table 3 posteriors extend to r_apo and a ~ 0.2–1 pc (15–40"), where the CMC cusp holds ~1.4–4e4 Msun, comparable to the
IMBH. So a, r_apo and P in Table 3 are not physical in their upper tails, and "uniform in P" ↔ "ρ ∝ r^−3/2" holds only
for a Keplerian potential (inferred).

**(b) Energy / boundness: yes, and this is where the mass information is (verified + inferred).**
- HB26's own diagnostics say the mass comes from boundness plus selection, not accelerations. The lower side is "set by the
  requirement that every star be bound" (§III.1). The upper side is set "mostly by the selection conditioning" (§III.4).
  Dropping the accelerations moves the median by −4% and the 99% limit by <1% (§III.3). Eq. 10 (M > v_2D² r_⊥ / 2G) contains no
  orbital element. Our likelihood agrees: the acceleration term changes −2 ln L by ≤ 1 across 1e4–6e4 in every cluster model.
- The cluster contributes v_esc,cl ≈ 62 (H24), 63 (Option A) or 76 (Option B) km/s at the centre. At M = 4.5e4 the Kepler escape
  speeds at the median r_3D are 129/123/125/84/75 km/s (A/C/D/E/F). The cluster is therefore **19–28% of v_esc² for A, C, D,
  36–45% for E and 41–50% for F**, the star that sets their floor (§IV.1). Constant Φ_cl does not change orbits, but it changes
  which phase-space region is populated, and the HB26 prior is exactly a phase-space density.
- HB26's prior is a step: f = const for E_K < 0 (and P < P_max), and 0 for E_K > 0. Any steady cusp+core DF is continuous across
  E_K = 0: a Bahcall–Wolf cusp matches the core f at |E| ~ σ², and IMBH-unbound "passers" continue at f ~ exp(−E_K/σ²).
  Toy estimate (inferred: isotropic, f continuous at E_K = 0, σ = 20, v_esc,cl = 63, uniform projection, at the median r_3D):
  among stars at F's location that pass v_2D > 62, **~43% are IMBH-unbound passers at M = 4.5e4** (E 28%, A 9%). So the
  §IV.1 argument (bound stars dominate in density near the IMBH) is true for all stars, but not for the near-escape stars
  that the selection picks.
- Bracketing, using the same code with only the potential changed (doc 10, HB26 centre fixed, ρ ∝ r^−1.5, selection on):
  point mass 3.8e4 [3.4, 4.7], 99% > 3.25e4; cored cluster + IMBH 2.5e4 [2.0, 3.5], 99% > 1.8e4. That is **−34% in the median and
  −45% in the floor**. Our uniform-f-to-total-v_esc is the generous extreme, like H24's quadrature rule. HB26's own v∞ ≈ 20 km/s
  test (floor 3.0 → 2.8e4) is close to the strict extreme. For F, v∞ = 28 km/s (the Maxwellian mode at σ = 20) gives 2.5e4 and
  40 km/s gives 1.9e4. The truth lies between, and the median is biased **high** by an amount we cannot yet pin down (≈ 10–35%).
- Varying P_max (×0.5, ×2: median 4.5/4.4) cannot probe this, because it only trims E_K < 0. Leave-one-out bounds one passer, not two.
- **The mocks cannot reveal it (verified).** They draw from the fitted Keplerian bound prior, so there are no passers and no cluster
  potential. They test calibration under a correct model, plus a β-misspecification. The 29% no-selection bias is a
  within-model result.

## 3. Other issues

- **Selection.** The cut is on true v_2D at 62. The real sample used a 3σ-above-62 rule on measured speeds (which removed B and G),
  χ² < 10 PM quality cuts and CMD membership. The effective cuts for E/F are ~64/63, small but close to their 67–70 km/s.
  P_F is normalised over IMBH-bound stars only, so passers are missing from the denominator too (inferred: this changes
  ∂ln P_F/∂M at low M). Per-star conditioning discards the count of fast stars, which is conservative and fair.
- **Mass floor eq. 10.** We reproduce it: F 3.0e4, A 2.3e4, E 2.3e4 at their centre. It is a Kepler-energy floor, not a dynamical one.
  The H24 version, (v² − v_esc,cl²) r_⊥/2G, gives 4.7e3 for F.
- **Star E.** MUSE +28.9 ± 2.7 (used) vs NIRSpec +5.8 ± 6.8 (Goold+26), 3.1σ apart. MUSE raises E's v_3D² by 17%. The HB26
  no-LOS variant shifts the median by +5%, so the effect is modest. They should run the NIRSpec variant (GO-5137 is "in preparation"
  in HB26). In our model, using NIRSpec for A–E moves the median 2.6 → 3.7e4.
- **Centre.** It is free, with (+0.05, +0.44)", and the mass anticorrelates with Δα (west → 5.5e4). The position comes mostly from
  "all five bound to one point" (§III.1). Under total-energy boundness that pull weakens. Our flat ±2" centre gives no upper
  limit (inferred transfer to their model).
- **Distance.** 5.43 kpc; M ∝ d³, so ×1.036 at 5.494 kpc (4.66e4; floor 3.3e4).
- **Correlated errors.** ρ = 0 for PMs and accelerations. HB26 flag a possible common RA acceleration offset (D, E, F +2σ, A −1.4σ).
  This matters little now, because the accelerations carry ≲ 5% of the information.
- **Brownian wandering (eq. 11).** r_w ~ 0.02 pc (0.77") and v ~ 0.09 km/s. Treating the IMBH as fixed is fine. Offset from the
  centre is not significant.
- **Unbound/ejected stars and contamination.** Unbound stars are acknowledged (§IV.1), and a bound/passing mixture is proposed for
  future work. Field contamination is negligible (H24). Binary-disruption products (González Prieto CMC) are not modelled.

## 4. Bottom line

- **Robust:** a central dark mass ≳ 1e4 Msun under any boundness criterion (ours 99% > 0.85–1.2e4; H24 2.1e4). The position is
  consistent with AvdM10 to ≲ 0.5". The acceleration forecast for star A is a clean test. The orbit-fitting machinery is careful
  (grid + cubature, Octofitter check, mocks, leave-one-out).
- **Conditional / likely biased high:** the 99% > 3.2e4 and the 4.5e4 median rest on "bound to the IMBH alone". That is a premise,
  not a measurement (HB26 say "it is an assumption", §IV.1). Forces are fine. The energy criterion is the issue, and it is the
  dominant information channel. The N-body comparison (39–47k) is the one independent check that includes the cluster, and it
  supports them, at low number statistics.
- **Cheap fixes:** (1) In eq. 8, replace the step prior by a continuous f(E) with E = v²/2 − GM/r + const_cl, e.g. a cusp
  matched to a lowered isothermal core, or the model's Eddington f. Their (z, v_z) cubature already supports it. Also report the
  §IV.1 mixture. (2) Recompute P_F under the same DF. (3) Use mocks drawn from a cluster+IMBH DF or N-body/CMC snapshots, with the
  real selection, so passers exist. (4) Leave out E+F together. (5) Run the NIRSpec v_LOS variant. (6) Ask H24 for covariances.
- **Paper 1:** cite HB26 as the Keplerian orbit-fit result (4.5e4, 99% > 3.2e4 at 5.43 kpc; ×1.036 at our distance). State that
  our fast-star term differs in the energy criterion (bound to IMBH + model potential), not in the forces. Their 99% floor (3.3e4
  scaled) sits at the top of Option A's G26 95% range [16.7, 34.5]k. Frame this as a premise difference, not a tension.
