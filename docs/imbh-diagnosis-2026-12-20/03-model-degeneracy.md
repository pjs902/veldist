# 03 — Does the model absorb the IMBH into other components? (2026-12-20)

Scope: hypothesis family "the bulk fit hides the IMBH inside the stellar-mass-BH (sBH) component, the M/L, or anisotropy". Data: Grid v3 (`$W/dr4std/grid_v3`, veldist histograms -> DYNAMITE chi2, 372 finished models, `NGC5139_output/all_models.ecsv`, copied read-only), its pocoMC GP posteriors (`pocomc_336_{free_kin,rs1_kin,free_g26}`), the input MGEs, and the paper-repo context notes. No jobs launched, nothing edited on the nodes. Scripts used: scratchpad `imbh03/{b,c,d}.py` (enclosed-mass tables; not committed).

**Verdict: as a pure "split" degeneracy, ruled out for this grid. Where the parameterisation does matter is the shape of the sBH profile, and that is untested. Rating: possible.** The bulk data in this pipeline pin the *total* central mass, and it is too small for a 4.5e4 Msun point mass. The best fits hold M(<5") ≈ 4e3 and M(<10") ≈ 1.5e4 Msun, and all of it is the extended sBH. A 4.5e4 IMBH is excluded because it adds mass inside 5", not because the sBH takes its place. When M_BH is forced up, the fit does **not** remove sBH mass from inside 10". The fixed CMC sBH shape ties the inner dark mass to the 20–100" dark mass the data also want. So the open question is whether a *decoupled* inner dark profile plus anisotropy can host 4.5e4. Grid v3 cannot answer that.

## (a) The sBH component as implemented (VERIFIED, code + config)

- `StellarBlackHolesMGE` (`$W/dynamite-prod/dynamite/physical_system.py` ~l.2095): a fixed 11-Gaussian spherical MGE (`mge_sbh_cmc5e3.ecsv`, from a CMC model). `mscale` multiplies the total mass; `rscale` multiplies every sigma at fixed mass. It is added to the potential only, independent of ml. A sum of Gaussians is flat at the origin, so it cannot form a cusp. Its innermost sigma is 3.44" × rscale.
- Total mass M0 = 4.68e4 Msun (my integration: 46,787). At mscale = rscale = 1, M0(<r) = 125 / 1,237 / 3,164 / 5,950 / 14,562 Msun at r = 2 / 5 / 10 / 20 / 50".
- Grid v3 prior: log10 mscale ∈ [−0.3, 1.0] and log10 rscale ∈ [−0.3, 0.5], so mscale ∈ [0.5, 10] and rscale ∈ [0.5, 3.2]; IMBH = Plummer, a = 0.01", log10 M ∈ [2, 5]; ml ∈ [2.1, 3.4]. At mscale = 10 and rscale = 0.5 the sBH can put ~6e4 Msun inside 10". **In mass, the component can mimic a 3–5e4 IMBH within 10". In shape it cannot: the mass is spread over sigma ≥ 1.7", not concentrated at a point.**
- Stars are negligible in the centre (VERIFIED from `mge.ecsv`, spherical approximation sigma·q^(1/3)). Omega Cen's ~90" core gives 3D L(<r) = 1 / 12 / 89 / 640 Lsun at 2 / 5 / 10 / 20". Times ml ≈ 2.45 that is **~220 Msun inside 10" and ~1.55e3 inside 20"**. So the central mass in every model is dark: IMBH plus sBH. M/L plays no role inside 10".
- Option-B segregation excess (`mge_seg_limepy_d017`, α = 1) holds 1 / 10 / 152 Lsun inside 10 / 20 / 50". It cannot mimic or cancel an IMBH, and it is off in Grid v3 anyway (7-D).

## (b) Enclosed masses in Grid v3 (VERIFIED from all_models.ecsv + MGEs)

Profile of the lowest kinchi2 by M_BH bin over all 372 models. dk = kinchi2 − min (10,830.1). S = sBH mass, T = total (IMBH + sBH + stars), both in Msun.

| M_BH bin | n | min dk | M_BH | mscale | rscale | ml | S(<10") | T(<5") | T(<10") | T(<20") |
|---|---|---|---|---|---|---|---|---|---|---|
| 100–300 | 126 | 0.0 | 165 | 6.52 | 1.45 | 2.447 | 13.9k | 3.7k | 14.3k | 28.8k |
| 300–1k | 49 | 4.0 | 418 | 6.27 | 1.42 | 2.443 | 13.8k | 4.0k | 14.4k | 28.5k |
| 1k–3k | 30 | 34.4 | 1.6k | 6.66 | 1.55 | 2.441 | 12.9k | 4.7k | 14.7k | 29.2k |
| 3k–10k | 38 | 63.3 | 5.0k | 5.88 | 1.38 | 2.464 | 13.3k | 8.6k | 18.5k | 32.0k |
| 10k–20k | 56 | 73.9 | 13.1k | 5.00 | 1.19 | 2.481 | 13.5k | 17.5k | 26.8k | 39.7k |
| 20k–30k | 38 | 98.2 | 20.7k | 4.52 | 1.00 | 2.487 | 14.3k | 26.3k | 35.3k | 49.2k |
| 30k–50k | 19 | 147.6 | 38.6k | 4.06 | 1.37 | 2.522 | 9.3k | 41.2k | 48.2k | 58.0k |
| 50k–100k | 16 | 179.7 | 51.9k | 3.55 | 1.67 | 2.542 | 6.1k | 53.3k | 58.2k | 66.5k |

The 24 models with dk < 30 span:
- M_BH 100–800
- S(<10") 1.27–1.75e4
- T(<5") 3.4–7.1e3
- T(<10") 1.33–1.80e4
- T(<20") 2.7–3.5e4
- mscale 4.5–6.9, rscale 1.0–1.5, ml 2.40–2.50

pocoMC kin-only posterior (`pocomc_336_free_kin`, κ = 0.69, σ_mc = 2.08; samples are stored as log10 for m-bh, mscale and rscale; my propagation; q16/50/84):
- M_BH = 158 / 238 / 446
- T(<2") = 462 / 556 / 755
- T(<5") = 3.8 / 4.0 / 4.4k
- T(<10") = 14.2 / 14.6 / 15.1k
- T(<20") = 28.5 / 29.0 / 29.6k
- total sBH mass 2.90 / 2.98 / 3.04e5 Msun, i.e. **9.3% of the stellar mass**. That is above Baumgardt+19 (4.6%, 1.65e5) and close to Dickson (8.3%, IMBH-free).
- rs1 (rscale fixed at 1): mscale 4.69, M_BH 244.
- free_g26 (soft fast-star escape term on): M_BH 11.9k, mscale 6.36, rscale 1.54, logZ −77.5 vs −25.4 for kin-only. The fast-star term and the bulk pull in opposite directions; the bulk wins on the sBH parameters.

Reading:
1. **The central mass is constrained, but not the way the hypothesis proposes.** At fixed T(<10"), the no-IMBH class reaches dk = 0 at T10 ≈ 1.3–1.6e4. The M_BH ≥ 1e4 class never gets below T10 ≈ 1.6e4, and its best (dk 74) sits at T10 2.5–3.2e4. In each class the minimum is sharp in T(<5"), T(<10") and T(<20") (full tables in `imbh03/c.out`).
2. **There is no M_BH–sBH trade inside 10".** Up to M_BH ≈ 2e4, the best-fit S(<10") stays at 1.3–1.4e4 and the IMBH is simply added on top. Only above 3e4 does the fit shed inner sBH mass (9.3k, 6.1k), and it still pays dk 148–180. A true split degeneracy would show S(<10") falling one-for-one with M_BH at constant dk.
3. Posterior correlations (weighted, log parameters): corr(M_BH, mscale) = +0.13, corr(M_BH, rscale) = +0.13, corr(M_BH, ml) = −0.12. The strong ones are mscale–rscale +0.90 and mscale–ml −0.57: the sBH trades with M/L and with q (+0.79), not with the IMBH. This posterior sits at M_BH ~ 240, so these correlations only describe the low-mass corner.
4. The IMBH ladders at fixed geometry (iters 28–30; q 0.412–0.430, ml 2.33–2.46) agree. Rows with mscale 5.35 → 4.4 at rscale = 1 and M_BH 116 → 30k cost +121 (dk 128.8 → 250.0). In the iter-29 ladder (rscale 1.5 → 2.7), M_BH 2k costs +0.4, 7.5k +20, 10k +43, 25k +152, 28k +89.
5. Noise scale (not my family, flag only): σ_mc = 2.08 per model from the GP fit. If kinchi2 were a calibrated χ², Δ ≈ 150 at 4e4 would be decisive. The histogram χ² with veldist-correlated bins and κ = 0.69 is not obviously calibrated. The mock tests (other report) should set the scale.

## (c) Anisotropy and M/L(r)

- M/L(r) is irrelevant inside 20" (stars are ≤ 1.5e3 Msun there). Option-B cannot help (above). VERIFIED.
- Anisotropy: Schwarzschild orbit superposition is free in β(r), so a tangentially biased core is already allowed. It is restricted only by (i) the KL regulariser toward the luminous-mass shell prior (λ = 0.5) and (ii) inner orbit coverage: logrmin = −0.5, nE = 30, and only ~200 Msun of tracer light inside 10". **β(r) has not been inspected for any Grid v3 model:** grid models were run with `qgrid_light_only: true`, so no intrinsic moments exist on disk (VERIFIED by config comment and directory listing). We therefore cannot yet say whether the forced-IMBH models fail because they *cannot* go tangential, or because tangential orbits still fail the HST PM σ_R and σ_T separately. With PMs in both components plus LOS, the classic Zocchi+19 radial-anisotropy and sBH degeneracy should be largely broken (INFERRED). Baumgardt+19 find the centre isotropic out to 100".
- Hénault-Brunet+ note that Baumgardt+19 IMBH models predict a stronger central dispersion rise than observed. Our result is the same statement in mass terms: the bulk dispersion profile supports only ~4e3 Msun inside 5" (INFERRED link).

## (d) Physical consistency

- Our sBH template is a CMC remnant profile, rescaled by about 6×. (Corrected 2026-12-23: the CMC run is NOT IMBH-free; it holds a ~5e4 Msun black hole, arXiv:2507.06316, see doc 24.) Every IMBH-free fit puts omega Cen's central dark mass into sBHs: Baumgardt+19 at 4.6%, Zocchi+19 at F2 = 4.5% with mild radial anisotropy, Dickson at 8.3% (limepy cannot host a point mass), and ours at 9.3% (all from the context notes).
- Dickson's own phaseflow-limepy MAP has an IMBH of 19.5k *together with* f_sBH = 12% (context note; a point estimate at a bound).
- Theory expectation (FROM MEMORY, NOT VERIFIED against papers in `context/`, which has no N-body IMBH–sBH paper): a ~4.5e4 IMBH ejects and heats the central sBH sub-cluster through IMBH–BH binary encounters. The inner few arcsec should then be IMBH-dominated, with a flatter, more extended remnant distribution and fewer sBHs in total. Literature to pull: Leigh+14; Lützgendorf+13; Aros+20/21; Arca Sedda+19; Gieles+ BH-depletion work.
- Grid v3 therefore tests "IMBH on top of a full, unscoured, CMC-shaped sBH cluster". The cleaner physical alternative is "IMBH plus an sBH distribution with a central hole or a larger core" (rscale > 1 with lower inner mass). The iter-29/30 ladders (rscale up to 2.7) went that way and still cost +89 to +150 at 25–28k. But those runs had q, p, u and ml frozen and only one template shape.

## Bottom line for this family

- The IMBH is not absorbed into the sBH by mass trading. The bulk kinematics, as modelled, constrain M(<5") ≈ 4e3 and M(<10") ≈ 1.5e4 Msun.
- A 4.5e4 point mass exceeds that by 3–10× at r ≤ 10". It is rejected at Δkinchi2 ≈ 150–180 unless that χ² scale is badly miscalibrated.
- Remaining escape routes, each **untested**:
  1. an inner dark profile decoupled from the 20–100" sBH mass;
  2. a tangentially biased core that the regulariser or orbit sampling suppresses;
  3. the χ² scale;
  4. centre offset (0.45") or data issues near r < 5" (other families).

Side finding, INFERRED: in `pocomc_336_free_kin/pocomc_posterior.npz` the 'p-stars' and 'u-stars' columns are identical (corr 1.00, identical quantiles), while the GP was trained on theta/phi/psi. The p/u summary is likely mislabelled or mis-transformed. Check before quoting p or u.

## Decisive tests (fast-iteration design)

Orbit-library reuse across M/L is **excluded**: it is not verified. grid_v3/README hard-locks it off because spline negative cells and smearing exceed σ_mc. Each new potential below is a fresh integration with the production stack (dynamite-turbo/prod, DYNAMITE_PM_FLOAT32=1, DYNAMITE_QGRID_LIGHT_ONLY=1, dprkn8, mf_wseqp). Measured wall time: Grid v3 iters 28 and 29 = 28.1 and 30.4 min per 12-model batch (`*_done.json`). Per-model cost is 6.4–6.8 core-h (README).

1. **Where is the IMBH penalty? Re-score only, no integration.** For the 36 ladder models (iters 28–30) and the 24 models with dk < 30, compute kinchi2 per aperture and per dataset from the existing `orbit_weights.ecsv` plus orblibs, binned in radius (<2", 2–5", 5–10", 10–20", 20–100", >100").
   - If the +74 to +180 comes from r < 10" HST PM, the data reject the central mass directly.
   - If it comes from 20–100", it is the coupling through the fixed sBH shape (route 1).
   - Cost: re-projection only, est. minutes per model (INFERRED; per-model weight-solve wall time not measured here). Under 1 h on one node.
2. **Decoupled inner dark mass with free anisotropy. One integration batch.** 12 models at M_BH = {0, 1.5e4, 3e4, 4.5e4} × 3 inner-sBH variants:
   - split the template into inner (sigma < 15") and outer Gaussians with independent mscale;
   - inner set to {0, best, 0.5×best};
   - outer fixed at the posterior best; q, p, u, ml at the MAP.
   - Run the final solves with `qgrid_light_only: false` so β(r) can be read.
   - If 4.5e4 plus an emptied inner sBH reaches dk ≲ σ-scale and its β(r < 10") is tangential, the degeneracy is real and anisotropy-mediated. If dk stays ≥ 100, the bulk genuinely caps M(<5").
   - Cost: ~30 min wall per 12-model batch (measured above), ~80 core-h.
3. **Mock recovery. One batch plus solves.** Project the best 4.5e4-IMBH model (from test 2, or iter-25 38.6k) into mock veldist histograms with the real per-aperture N and errors, then refit with the Grid v3 setup on a 12-model M_BH ladder. Confirm on one full-resolution model that the cheaper library is equivalent.
   - If the pipeline cannot recover an injected 4.5e4 IMBH, the non-detection is a method limit, not a data result.
   - Cost: ~30–60 min wall for the ladder, plus mock building (minutes, local veldist on a node).
