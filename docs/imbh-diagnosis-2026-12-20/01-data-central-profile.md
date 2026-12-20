# 01 — Do the data as prepared hide the IMBH? (central profile, centre, cuts, apertures)

Date 2026-12-20. Read-only diagnosis; nothing launched, nothing committed. Scripts and JSON outputs are in
\`docs/imbh-diagnosis-2026-12-20/01-data-central-profile/\` (py2–py11; py2 must run first: it writes \`hq_centre.npz\` that py3/py9–11
read; they take the scratch dir as argv[1] and need \`node/hst_hq_mask.npy\`, \`node/hst_veldist_bins.dat\`, \`node/mge.ecsv\` copied from the node).

Inputs examined (production Grid v3 pack, \`$W/dr4std/pack_v2_gg_floor/\`, from \`grid_v3/config_draft.yaml: input_directory\`):
HST \`hst_veldist_pm_2dhist.npz\` (1,406 apertures, K = 23, ±82.8 km/s, h = 7.20 km/s, built by \`pack_v2_scripts/rebuild_hst_pm_gg.py\`
from \`addback_ell/data/astrometry.fits\` + \`hst_hq_mask.npy\` = oMEGACat \`selection_hq_astrometry_and_membership == 1\`), MUSE
\`veldist_kinematics.ecsv\` (166 bins, 21 × 8.02 km/s). Star level: the same \`astrometry.fits\` (local copy in \`~/research/fast-stars/bella_fitting/\`,
same byte size as the node file) with the node hq mask; MUSE from \`omegaCen/dynamite_dataprep/merged.parquet\` with the builder's cuts
(24,928 stars, equal to the pack count).

## Verdict

**Ruled out as the primary cause; a secondary, quantifiable contributor.** The prepared bulk data do contain the central rise, and
it has the amplitude a 4.5e4 Msun IMBH predicts. The problem is that, with the stars that survive the HQ cut, a 4.5e4 point mass and
a concentrated extended dark mass (~5e4 Msun, Plummer a ≈ 0.2 pc ≈ 7.5") predict nearly the same aperture dispersions: they differ
by 0.63 and 0.38 km/s in the two innermost HST apertures and by < 0.05 km/s everywhere else. The discriminating information is
Δχ² ≈ 2.4 (aperture level) and ≈ 3.7 even with 1.5" rings. That is a sample-size limit (127 HQ stars inside 3"), not a prep bug.
What the prep does do is decide the sign of that weak signal: the HQ cut removes 5 of the 7 Häberle fast stars, and whether they are
in or out swings the isotropic-Jeans IMBH(4.5e4)-vs-dark-Plummer Δχ² from −0.7 (in) to +13.7 (out); the production HQ sample gives +5.4.

## (a) Central dispersion profile at star level — VERIFIED (measured)

ML Gaussian σ with per-star errors, σ_1D = sqrt((σ_R² + σ_T²)/2), HQ sample, centred on AvdM10 (ring_profile.json):

| R (") | N | σ_1D (km/s) | ± |
|---|---|---|---|
| 0–1 | 15 | 22.3 | 2.9 |
| 1–2 | 40 | 18.8 | 1.6 |
| 2–3 | 72 | 22.6 | 1.3 |
| 3–5 | 224 | 21.0 | 0.7 |
| 5–7.5 | 437 | 21.4 | 0.5 |
| 7.5–10 | 561 | 20.4 | 0.4 |
| 10–13 | 811 | 20.0 | 0.35 |
| 13–20 | 2680 | 20.25 | 0.2 |
| 20–30 | 6107 | 19.73 | 0.13 |
| 30–50 | 19582 | 19.45 | 0.07 |
| 50–80 | 45917 | 18.94 | 0.04 |

The profile is not flat: it rises by about 1.5–2 km/s from 30–50" to 3–7.5", and is flat-to-noisy inside 3". This matches AvdM10
as summarised in \`oCen_Dynamite_Paper_I/context/Anderson2010.md\` ("increases gradually inwards, flat within central ~15"", central
22.8 ± 1.2 km/s depending on centre). Our 0–3" value is 21.5 ± 1.0 km/s. I did not check Watkins+15, Kamann+18 or Häberle+25 central
values number by number.

**Pack vs star level (VERIFIED).** Star-level σ in the 9 innermost pack apertures, computed from the same stars, matches the veldist
histogram σ (cell masses, −h²/12) to ≤ 0.26 km/s per component (e.g. ap 9: star 21.19/21.31, pack 21.27/21.33; ap 4: 20.61/20.87 vs
20.68/20.87). The deconvolution does not deflate the centre.

**MUSE (VERIFIED):** only 11 HQ MUSE stars inside 5", 79 inside 10", 151 inside 15"; the innermost MUSE aperture has centroid R = 15"
and 900 arcsec². MUSE carries essentially no information at R < 13".

**Model comparison (INFERRED, toy model).** Spherical isotropic Jeans on the production MGE (circularised), constant Υ fitted to
25–100" (py3, py9). Constant-Υ light with no dark mass predicts a *falling* central profile (18.6 km/s at 0–5") and is excluded
(χ² ≈ 164 over the 9 rings at R < 30"). A 4.5e4 IMBH alone predicts the rings 24.1/22.9/22.2/21.55/20.97/20.54/20.22/19.86/19.56,
which fit the data at χ² = 14.6 for 9 rings, and reproduces the pack apertures (ap 9 predicted 21.37 vs 21.3 measured; ap 4 20.99
vs 20.78). With a free extended dark Plummer component added (rings 0–80", 11 points):

| M_IMBH | χ² | best dark mass, a |
|---|---|---|
| 0 | 7.4 | 5.5e4, 0.2 pc |
| 1e4 | 7.9 | 4.3e4, 0.2 pc |
| 2e4 | 7.8 | 4.0e4, 0.4 pc |
| 3e4 | 8.5 | 4.1e4, 0.8 pc |
| 4.5e4 | 12.8 | 8.5e3, 0.8 pc |
| 6e4 | 30.8 | 0 |
| 8e4 | 106 | 0 |

So in the HQ bulk sample 0–3e4 are indistinguishable, 4.5e4 costs Δχ² ≈ +5, and ≥ 6e4 is excluded. That is the same qualitative
pattern as the grid ("bulk prefers no IMBH by ~13") and as the Baumgardt statement that a much heavier IMBH over-predicts the rise.
The Δχ² against 4.5e4 is set almost entirely by the 1–2" ring (18.8 ± 1.6 km/s, σ_T = 15.0 from 40 stars).

## (b) Centre — VERIFIED

Paper 1 uses AvdM10 (201.696833, −47.479569; \`pack_v2_scripts/centre.py\`) for HST, MUSE, Gaia and RVS. Hénault-Brunet+26 places the
IMBH at (+0.05", +0.44") from it (arXiv HTML, Table 2); Häberle+24's MCMC position is (+0.65", +0.42"), 0.77" NE. The MGE was
fitted at the Häberle MCMC centre (MGE header), which has no effect for its ≥ 2" round inner Gaussians.

Effect of the offset, computed by placing the 4.5e4 Keplerian increment at the offset position and star-weighting over the real
HQ positions (pred.json): ≤ 0.15 km/s in every pack aperture (ap 9: 21.37/21.32/21.25 for AvdM10/HB26/H24; even a 1" offset gives
21.27), ≤ 0.4 km/s in the 0–1" ring, and < 0.1 km/s beyond 2". The data-side profile re-centred on HB26 or H24 changes only within
noise (e.g. 3–5": 20.98/21.04/21.04). Note that the HST pixel grid has a pixel corner exactly at the AvdM10 centre, so the innermost
apertures (ap 9: 3 of the 4 central 5" pixels plus 2 more; ap 4: the fourth) straddle the centre. **Centre: negligible.**

## (c) Errors, cuts, clipping, truncation — VERIFIED

- **Errors:** median corrected PM error is 1.7–1.8 km/s per component at R < 13" (0.065 mas/yr), against σ ≈ 21; err/σ ≈ 0.085.
  Scaling all errors by 0.8 or 1.2 changes σ(R < 13") by +0.03/−0.03 km/s. Error inflation cannot deflate the centre. No error
  rescaling is applied in the HST builder (it uses \`pm*_corrected_err\` as is).
- **Grid truncation / off-grid drop:** 0 of 30,529 HQ stars inside 50" have a component beyond ±82.8 km/s; the per-aperture edge
  mass is ≤ 1e-4. Fast stars A (pm2 = −89 km/s) and C (pm2 = −98) would be off the grid, but they are not in the HQ sample anyway.
- **Outlier clipping:** none in the pipeline. A 3σ clip (as Häberle+25 do) changes σ by ≤ 0.05 km/s at R > 3" (AvdM10 centre).
- **HQ astrometry + membership cut — the one cut that matters.** Inside 15" it keeps 2,804 of 7,824 stars with PMs (36%).
  Of the 7 fast stars, only D and F are in the pack: A, B, E, G fail \`selection_hq_astrometry\`, and C passes astrometry but fails
  membership (merged.parquet flags). Inside the Häberle fast-star quality sample (their astrometric cuts, no CMD), HQ retention is
  0.51–0.55 for v < 60 km/s but 0.20 (R < 10"), 0.18 (10–30") and 0.10 (30–100") for v > 60 km/s. Given HQ astrometry, the membership
  flag keeps 0.92 at v < 60 and 0.71–0.77 at v > 60. At large radius the high-v stars are mostly field stars, so part of this is
  correct, but in the centre it removes real cluster fast stars.
  Effect on σ (Häberle astrometric cuts + their CMD, py6): 0–3" σ = 22.5 ± 0.8 with the 5 fast stars that sample contains,
  20.7 ± 0.7 without them, against 21.5 ± 1.0 for HQ. The non-HQ stars have σ about 1.1 km/s higher at every radius (20.55 vs 19.45 at
  30–50"), so the overall sample offset is ~0.4 km/s and roughly uniform; it is not a central effect except through the fast stars.
  In the Jeans toy, the IMBH(4.5e4)-minus-no-IMBH Δχ² is +5.4 (HQ), −0.7 (Häberle+CMD with fast stars), +13.7 (same without).

## (d) Aperture geometry — VERIFIED (geometry), INFERRED (information loss)

HST pixels are 5"; the innermost apertures are 100–125 arcsec² (R_eff 5.6–6.3"). Their stars span R = 0.3–11" (ap 9: 519 stars,
median R 5.1"; ap 4: 455, median 7.1"). Seven apertures (~3,000 stars) have centroids inside 13.7". Per-aperture σ error is
≈ 0.66–0.81 km/s per component. A 4.5e4 IMBH raises σ in the 0–1" ring to 24.1 km/s, but only 21.4 in ap 9 (2.7 km/s of contrast is
averaged away).

Against the extended-dark alternative, the IMBH signal in the pack is +0.63 (ap 9) and +0.38 (ap 4) km/s and |Δ| ≤ 0.05 elsewhere:
Δχ² ≈ 2.4 at aperture level vs ≈ 3.7 for 0–1.5/1.5–3/3–5" rings on the same stars. Finer central apertures recover about 50% more
information, but the bulk-only limit stays at ~2σ because there are only 127 HQ (or 228 Häberle-quality) stars inside 3".

## Summary of effects on σ(R < 13") (and on the IMBH-specific signal)

| effect | Δσ, R < 13" | IMBH vs dark-mass leverage |
|---|---|---|
| centre offset 0.45–0.77" | ≤ 0.15 km/s per aperture | negligible |
| PM error scale ±20% | ∓0.03 km/s | none |
| grid truncation / off-grid drop | 0 stars affected | none |
| veldist deconvolution vs star-level | ≤ 0.26 km/s, no sign bias | none |
| HQ cut (fast stars out) | 0–3": −1.0 to −1.8 km/s; R > 3": uniform ~−0.4 | Δχ² swings by ~14 between "fast stars in" and "out" |
| 5" apertures vs 1.5" rings | 0–1": 24.1 → 21.4 predicted | Δχ² 3.7 → 2.4 |

## Decisive tests (all reuse existing Grid v3 orbit libraries where possible; no M/L library reuse)

1. **Zero-compute check (~10 min wall, read-only):** read the projected aperture σ of the best IMBH model and the best
   no-IMBH model from \`grid_v3/NGC5139_output\` for HST apertures 9, 4, 67, 24, 254, 30 and 199. If the two models differ by
   ≲ 0.6 km/s in ap 9/4 and match the data elsewhere, the grid is showing the bulk-data degeneracy predicted here, and data prep is
   cleared.
2. **Selection ablation, solve-only (~1–2 h wall):** rebuild the full HST pack (all 1,406 apertures, same bins, same gg_core settings
   and \`rebuild_hst_pm_gg.py\`) from a sample that keeps the fast stars: HQ plus the 5 rejected fast stars, or the Häberle quality+CMD
   sample. The veldist rebuild is ~1 h on 16–32 cores. Then run weight-solve-only on the existing Grid v3 libraries of the top
   ~10 IMBH and no-IMBH models (minutes each, dynamite-turbo, \`DYNAMITE_PM_FLOAT32=1\`). Report Δ(−2lnL)(IMBH − no-IMBH) against
   σ_mc. The toy predicts a shift of a few units at aperture level. Rebuild every aperture, not only the central ones: the non-HQ
   sample is ~0.4 km/s hotter everywhere.
3. **Central sub-apertures (new integration, ~1–1.5 h wall):** replace ap 9/4 with 1"–1.5" central rings. Aperture binning is baked
   into the orbit library at integration, so I did not find a solve-only route. Integrate only 2–4 models (best IMBH 4.5e4, best
   no-IMBH, one 2e4) with dynamite-turbo, dprkn8, PM_FLOAT32 and QGRID_LIGHT_ONLY at ~6.5 core-h per model (≈ 25 min each on 16
   cores, 4 in parallel). The forecast gain is only Δχ² ≈ 2.4 → 3.7. Run it only if test 2 shows the central apertures carry the
   decision.

Not checked: Watkins+15, Kamann+18 and Häberle+25 central profiles in detail; anisotropy in the toy (isotropic only); the Gaia/RVS
packs (no data inside 289"/6'); and why A, B, E, G fail \`selection_hq_astrometry\` (the flag's sub-criteria are not in merged.parquet).
