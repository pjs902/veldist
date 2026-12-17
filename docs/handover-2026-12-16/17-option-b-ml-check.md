# 17 — Option-B mass-segregation M/L component: check before Grid v2/v3 uses it

Date: 2026-12-17. Read-only review, nothing committed. Covers dynamite ddd9a96 (`MassSegregationMGE`), the build script
`experiments/fitstat/inference/build_option_b_mge.py` (laptop) and its node copy, the node outputs in
`dr4std/option_b_ml/`, and `grid_v3/config_draft.yaml` (component `seg`, `mge_pot: mge_seg_limepy_d017.ecsv`,
alpha in [0, 2], step 0.25).

Figure: `experiments/fitstat/inference/figs/option_b_ml.png`
- (a) local 3D Upsilon(r)/Upsilon_0 = 1 + alpha rho_seg/j_lum;
- (b) projected Upsilon(R)/Upsilon_0;
- (c) local 3D Upsilon including the sBH MGE at f_M = f_r = 1 (Upsilon_0 = 2.7);
- (d) enclosed masses: stars, Delta Upsilon_0 = 0.1, seg excess at alpha = 1 and 2, the sBH envelope over the current prior, the IMBH band.

All profiles are sphericalised (sigma_eff = sigma sqrt(q)) from `grid_v3/input/{mge,mge_seg_limepy_d017,mge_sbh_cmc5e3}.ecsv` at D = 5.494 kpc.
Those three files are byte-identical to the `counterfactuals/input_D525` and `option_b_ml` copies. Upsilon_0 = 2.7 is used for Msun numbers. The config fiducial is 2.955, so scale the numbers up by about 9% for that.

## Verdict

- The code path (alpha = 0 gives a byte-identical `parameters_pot.in`, and the excess goes into the potential only) is fine as reviewed. I did not re-run its tests.
- The profile comes from a real multi-mass model, but it is only partly calibrated. Its documentation overstates that calibration.
- Physically, the component supplies only the outer rising leg of the U-shaped M/L. The inner leg comes entirely from the sBH/IMBH components.
- It is not degenerate with sBH or M_BH under the current sBH prior. Its degeneracy is with ml.
- **Recommendation: keep the component and alpha free, but bound it at [0, 1.5]. Do not tie it, and do not fix sBH. Relabel what alpha means (details under Q4). Revisit the bound if the sBH prior is widened toward about 4e5 Msun, because a three-way ml–alpha–sBH degeneracy then opens at 100–300″.**

## Q1. Where the excess profile comes from

The profile is a multi-mass LIMEPY model (Gieles & Zocchi 2015 DF), not a hand-drawn shape. Its ingredients are partly hand-made:

- **Mass bins.** A broken power-law IMF with slopes a1, a2, a3 = 0.83, 1.19, 2.28, attributed to "Dickson+23/24 NGC 5139". I did not check these slopes against the paper (the ADS tool was down; another agent is reading Dickson+2026).
- **Evolved population.** There are 12 MS bins plus a TO/RGB bin. WDs are lumped into 3 bins (0.56, 0.72, 1.05 Msun) with a coarse IFMR, and NSs are retained at 10%. There are no BHs (f_BH = 0).
- **Luminosities.** The light weights are hand-made: L ∝ m^4.2 per MS star, with ad hoc boosts of ×42 for the 0.79–0.82 bin and ×6 for the 0.75–0.79 bin. The code comment calls this "MIST/BaSTI", but no isochrone is used.
- **Fit.** Only (phi0, g, r_h) are fit, to the **surface-brightness shape** of `mge.ecsv` (5–2200″). The total mass is fixed at 3.5e6 Msun. No kinematics and no mass-function data enter the fit, and a soft penalty keeps r_t at 2400–3600″. The result is phi0 = 4.34, g = 1.75, r_h = 11.1 pc, r_t = 3630″ and SB rms = 0.028 dex.
- **Delta and the eta calibration.** delta = 0.17 is a choice. The docstring says delta is "calibrated to oMEGACat VI" (eta(30″) = 0.088 ± 0.017, eta(287″) = 0.049 ± 0.009; I did not check these values either). The model gives **eta(30″) = 0.050 and eta(287″) = 0.029** (from `option_b_mge_fit.json`). Both are about 2.2 sigma below those values, so **the "matching oMEGACat VI" wording in the ECSV header is false**.
  - The laptop docstring states this honestly and then claims that alpha up to 2 spans the observed level. That claim is unproven, because alpha scales Delta rho, not eta. See Q4 for the bracket.
- **Excess and normalisation.** The excess is Delta rho = (f_u − 1) j_lum, with f_u = rho_tot / j_lum normalised to its minimum inside 50″ and floored at 1. It is then fitted by NNLS with 4 spherical Gaussians (sigma = 251, 490, 846, 1760″).
- **Comparison with the literature.** This is a weaker construction than a published multimass fit of omega Cen (Dickson+, Baumgardt N-body, Zocchi+, Hénault-Brunet+). Those fit kinematics and mass functions together. None of their best-fit models was used here.

**Provenance is split.**
- The deployed ECSV (4 Gaussians, sigma = `sig_lum[10:]*sqrt(q)` of `mge.ecsv`, extra mass 14.96%) matches the **laptop** script variant (column-normalised NNLS). I re-integrated it and got seg_tot/L = 0.1496.
- The **node** copy of the script has a different md5. It uses 16 geomspace sigmas and plain NNLS.
- `option_b_mge_fit.json` (fid: n_kept = 5, extra 15.43%) describes the node variant's MGE, not the deployed file.
- The ECSV header text is also not what either script writes.
- So **the saved diagnostics do not validate the file Grid v3 loads**. The f_u checkpoints below come from that JSON. The LIMEPY target is the same in both, and only the MGE differs.

## Q2. Physical sensibility (U-shaped M/L)

LIMEPY target f_u, delta = 0.17 (3D local, relative to its minimum):

| r [″] | 1–10 | 30 | 50 | 100 | 200 | 300 | 600 | 1000 | 2000 |
|---|---|---|---|---|---|---|---|---|---|
| f_u target | 1.000 | 1.002 | 1.006 | 1.023 | 1.074 | 1.127 | 1.229 | 1.286 | 1.332 |

Deployed MGE, measured here (per unit alpha):

| r [″] | 3 | 10 | 30 | 100 | 300 | 600 | 1000 |
|---|---|---|---|---|---|---|---|
| local 3D rho_seg/j_lum | 0.015 | 0.016 | 0.023 | 0.035 | 0.099 | 0.186 | 0.315 |
| projected Sigma_seg/Sigma_lum | 0.049 | 0.049 | 0.053 | 0.066 | 0.125 | 0.224 | 0.319 |
| enclosed M_seg/L(<r) | 0.015 | 0.016 | 0.020 | 0.030 | 0.065 | 0.102 | 0.131 |

- **Centre (remnant-dominated).** The excess is **flat**. A cored, BH-free LIMEPY model with delta = 0.17 puts no net central M/L rise in the non-BH species: the heavy WDs and NSs are offset by the depletion of low-mass MS stars.
  - The MGE adds a spurious 1.5–2% × alpha (3D) floor in the core, because the target there is 1.000. In projection the floor is about 5% × alpha and flat out to about 100″, because the line of sight crosses the outer excess. Inside the HST field that is a pure Upsilon shift.
  - The rise toward the centre in panel (c) is **entirely the sBH MGE** (and the IMBH): local Upsilon/Upsilon_0 is about 60 at 1″ and falls to about 1 at 100″.
  - So the user's U shape is produced by the sBH/IMBH plus this component together, not by this component alone.
- **Giant-dominated middle (~50–200″).** The minimum of the total M/L sits at about 100″. That is consistent with the requirement.
- **Outskirts.** M/L rises, from low-mass MS stars and 0.56 Msun WDs, as the requirement asks.
  - Local 3D Upsilon/Upsilon_0 at 1000″ is 1.16, 1.32 and 1.63 for alpha = 0.5, 1 and 2.
  - Enclosed Upsilon/Upsilon_0 at r → ∞ is 1.075, 1.15 and 1.30.
  - The shoulder at about 800–2000″ in panels (a) and (b) is a 4-Gaussian MGE artifact. The ECSV header itself reports max |Delta f_U| = 4.35% over 400–2500″.
- **Total mass.** At Upsilon_0 = 2.7 the total is 3.53e6 (alpha = 0), 4.06e6 (alpha = 1) and 4.59e6 Msun (alpha = 2), plus 4.7e4 sBH and the IMBH. Literature masses for omega Cen are about 3.5–4e6 Msun (from memory, not checked).
  - So alpha = 2 is plausible only if ml moves down. Over the outer data, ml and alpha trade total mass.
- **f_BH = 0 inconsistency.** The template has f_BH = 0, while DYNAMITE keeps an explicit sBH population. Retained BHs suppress the segregation of visible stars. Template E in `limepy_option_b_templates.json` (f_BH = 0.059, delta = 0.43) gives only 6.4% extra mass, against 15.4%. Its SB fit is poor (0.23 dex), so treat this as a direction only. It still argues against a large alpha upper bound.

## Q3. Degeneracy with sBH and M_BH

Enclosed mass [Msun], Upsilon_0 = 2.7. In the sBH rows, M(<r; f_M, f_r) = f_M · M_sBH(<r/f_r), with M_sBH,tot = 4.68e4.

| r [″] | 10 | 30 | 60 | 100 | 200 | 300 | 600 | 1000 |
|---|---|---|---|---|---|---|---|---|
| stars Upsilon_0 L(<r) | 249 | 5.36e3 | 3.35e4 | 1.28e5 | 5.88e5 | 1.16e6 | 2.57e6 | 3.19e6 |
| Delta Upsilon_0 = 0.1 | 9.2 | 199 | 1.24e3 | 4.74e3 | 2.18e4 | 4.30e4 | 9.51e4 | 1.18e5 |
| seg, alpha = 1 | 3.96 | 107 | 843 | 3.80e3 | 2.69e4 | 7.50e4 | 2.63e5 | 4.18e5 |
| seg, alpha = 2 | 7.92 | 213 | 1.69e3 | 7.60e3 | 5.39e4 | 1.50e5 | 5.26e5 | 8.36e5 |
| sBH (1, 1) | 3.16e3 | 8.82e3 | 1.71e4 | 2.35e4 | 3.16e4 | 3.63e4 | 4.26e4 | 4.60e4 |
| sBH, current prior (f_M, f_r in [0.5, 2]): min–max | 618–1.19e4 | 2.24e3–3.42e4 | 4.41e3–5.12e4 | 7.28e3–6.33e4 | 1.17e4–7.84e4 | 1.41e4–8.53e4 | 1.81e4–9.31e4 | 2.06e4–9.36e4 |
| sBH f_M = 8.5 (~4e5), f_r = 1 | 2.69e4 | 7.49e4 | 1.45e5 | 2.00e5 | 2.69e5 | 3.08e5 | 3.62e5 | 3.91e5 |
| sBH f_M = 8.5, f_r = 2 | 1.05e4 | 3.81e4 | 7.49e4 | 1.24e5 | 2.00e5 | 2.40e5 | 3.08e5 | 3.50e5 |
| sBH f_M = 8.5, f_r = 4 | 1.97e3 | 2.02e4 | 3.81e4 | 6.30e4 | 1.24e5 | 1.70e5 | 2.40e5 | 2.91e5 |
| IMBH | 1e4–3e4 | (point mass) | | | | | | |

**Inside 30″.**
- The seg excess at alpha = 2 is 213 Msun. That is 0.6–10% of the smallest sBH in the prior, 0.7–2% of the IMBH, and about equal to Delta Upsilon_0 = 0.1.
- Fitting M_seg(<r) over 1–30″ by c·M_lum alone leaves a 7.7% relative rms residual, with c = 0.016 per unit alpha. Adding the sBH profile gets the residual to 4.5%, with an sBH coefficient of about 0 (negative). Adding a point mass changes nothing.
- So **inside 30″ alpha_seg is a 1.6%-per-unit Upsilon rescaling and has no overlap with sBH or M_BH**. One alpha step (0.25) is about 0.4% of Upsilon. One ml minstep (0.1) is about 3.7%.

**Where alpha is identified.**
- alpha departs from an Upsilon rescaling only at r ≳ 100–300″. Over 1–300″, M_lum alone fits M_seg only to a 45% residual, and over 1–1000″ to a 66% residual.
- The data reach those radii. I read pixel radii from the aperture/bins grids, assuming arcsec centred on the cluster:

| data set | max R | p90 R | fraction of pixels beyond 300″ |
|---|---|---|---|
| Gaia | 3373″ | 1842″ | 99.8% |
| LVM | 1312″ | 807″ | 97% |
| RVS | 4306″ | 1497″ | 100% |
| HST | 403″ | 291″ | — |
| MUSE | 393″ | 286″ | — |

  So alpha is data-identified, mainly by Gaia, LVM and RVS, and is not prior-dominated.

**Under the current sBH prior (≤ 9.4e4 Msun).**
- There is no meaningful sBH–alpha overlap. Over 1–300″ the best joint fit gives a negative sBH coefficient, and adding sBH lowers the residual only from 45% to 37% (f_r = 1) or 33% (f_r = 2).
- The M_BH–sBH degeneracy is the known central one, and alpha does not enter it.

**If the sBH prior is widened to about 4e5 Msun (f_sBH = 12.14% from the other analysis, coordinator FYI).**
- That sBH dominates the inner mass. At f_r = 1 it holds 7.5e4 Msun inside 30″, against 5.4e3 in stars, and 2.0e5 inside 100″, against 1.3e5 in stars.
- The **sBH ↔ M_BH** degeneracy then grows sharply: at f_r = 0.5 there are already 5e4 Msun inside 10″, more than any IMBH in the 1–3e4 range. This is independent of alpha.
- With f_r ≳ 2–4, a 4e5 sBH carries 1.2–2.4e5 Msun at 200–300″. That is the same order as seg at alpha = 2 (5.4e4–1.5e5) and as a few × Delta Upsilon_0 = 0.1. **A three-way ml–alpha–sBH trade then opens at 100–300″.**
  - The best fit of M_seg over 1–300″ by {M_lum, M_sBH(f_r)} has a residual that drops from 45% to 26% (f_r = 4) and 18% (f_r = 8).
  - The sBH coefficient stays negative, so the degenerate direction is "raise alpha, raise sBH mass, lower ml" in some combination. The degeneracy is partial, not exact.
  - Widening the sBH prior therefore makes a free alpha with a wide bound worse-conditioned.

## Q4. Recommendation

**Keep the profile and the component, keep alpha free, and set alpha in [0, 1.5]** (step 0.25, minstep 0.05). Do not tie alpha, and do not fix sBH. Reasons:

1. **The data reach the radii that identify alpha.** Gaia, LVM and RVS extend well beyond 300″, so a free alpha is identified, and fixing it at 0 would impose constant M/L where the data can test it.
2. **Bracket for the "observed-eta" alpha.** With the good-SB family (delta = 0.12, 0.17, 0.23 → extra mass 10.5%, 15.4%, 19.3%), eta is roughly linear in extra mass. Reaching the observed eta values needs:
   - at 30″, extra mass of about 28% (23–34% at ±1 sigma), i.e. alpha ≈ 1.9 (1.5–2.3);
   - at 287″, about 26% (21–31%), i.e. alpha ≈ 1.7 (1.4–2.1).

   These are extrapolations beyond delta = 0.23. They also assume the delta-shape scales linearly, which it does not exactly do.

   The earlier template family (SB rms 0.084 dex) reaches eta(30″) = 0.10 at 18.9% extra mass already, i.e. alpha ≈ 1.2.

   So "observed eta" lies at alpha ≈ 1.2–1.9, depending on the LIMEPY calibration. Retained BHs (template E) push it lower.
3. **Why 1.5 rather than 2.** An upper bound of 1.5 covers the observed-eta level under either calibration. It avoids the alpha = 2, +30% outer-mass corner, which only fits if ml drops, and which the f_BH = 0 template already overstates. If the posterior piles up at 1.5, widen the bound then. Do not start at 2.
4. **Relabel alpha** in the config and paper. Say: "alpha = 1 is the delta = 0.17 SB-calibrated LIMEPY excess; observed-eta level ≈ 1.2–1.9 (model-dependent)". Drop "alpha = 2 = oMEGACat VI".
5. **Housekeeping before launch.** Regenerate the ECSV and its diagnostics JSON from **one** committed script version, so that the header text, the JSON and the file agree. Optionally exclude the core floor: the 4 broad Gaussians add 1.5–2% × alpha in 3D at r < 30″, where the target is 1.000. This is harmless, because ml absorbs it, but it is a known MGE artifact.
6. **If the sBH prior is widened to about 4e5 Msun, re-examine alpha.** The ml–alpha–sBH direction at 100–300″ then becomes live. The simplest defensible option is to keep alpha bounded at [0, 1.5] and check the ml–alpha–f_M,sBH posterior correlations in the first grid. The alternative is a single, physically consistent template that includes BHs (f_BH > 0) and is fit to SB plus eta.

## Not checked

- The literature values: the Dickson+ IMF slopes, the oMEGACat VI eta values, and omega Cen total-mass and M/L-profile comparisons (the ADS tool was down, and Dickson+2026 is with another agent).
- I did not re-run LIMEPY or the dynamite unit tests.
- The coverage numbers assume that the aperture coordinates are arcsec centred on the cluster, and that the bins-file order matches the grid. The radius statistics barely depend on the order.
- The degeneracy analysis compares enclosed-mass shapes, not kinematic likelihoods. The real conditioning depends on the data weights.
