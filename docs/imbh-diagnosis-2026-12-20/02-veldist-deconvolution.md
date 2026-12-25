# 02 — Does the veldist deconvolution suppress the IMBH signature? (2026-12-20)

Hypothesis family: the veldist step (prior, grid, floor, uncertainties) that turns discrete HST/MUSE stars into the Paper 1
DYNAMITE histograms removes or down-weights the central dispersion rise / high-velocity wings that a ~4.5e4 Msun IMBH
(Hénault-Brunet+ arXiv:2612.05975) would produce.

**Verdict: ruled out as the cause.** veldist reproduces the raw-star moments of the central apertures to <0.2 km/s in σ and
~0.1 in kurtosis, and the production prior (gg_core) recovers injected IMBH kurtosis without bias. The signal is already weak
*in the stars that go into veldist*. The strongest lead uncovered along the way is upstream of veldist: the HST
"hq astrometry + membership" selection keeps fast central stars at less than half the rate of slow ones (below; outside
this hypothesis family, flagged for the data-prep agent).

All numbers measured here unless marked INFERRED. Scripts: `docs/imbh-diagnosis-2026-12-20/02-scripts/` (node reads
piped over ssh to `$W/.venv/bin/python -`; Jeans and veldist simulations run locally, < 3 min each). Nothing launched,
nothing edited on the nodes, nothing committed.

## 1. What produced the Paper 1 histograms (VERIFIED)

- Grid v3 config: `input_directory: $W/dr4std/pack_v2_gg_floor/`.
- HST PM pack (`pack_v2_scripts/rebuild_hst_pm_gg.py`, summary `pack_v2_gg_work/hst/hst_gg_summary.json`):
  prior **gg_core**, **multinomial_floor = true**, 300 warmup / 1000 samples, target_accept 0.92, 1,406 apertures,
  610,821 stars, grid **23 x 23, ±82.81 km/s, cell 7.20 km/s**, `open_edges` not used.
- MUSE LOS pack: gg_core + floor, **21 bins, dv 8.02 km/s, centres ±80.2 km/s** (edges ±84.2). **No MUSE aperture lies
  inside 15"** (first at R = 15.0"; 4 apertures inside 30"). MUSE therefore carries no information inside the sphere of
  influence (~13").
- HST inside 15": **7 Voronoi apertures** (barycentres 3.5, 5.6, 11.2, 11.5, 12.5, 13.5, 13.7"), 331–519 stars each.
  Only **two apertures inside 10"**. Median per-star PM error 1.6–1.8 km/s per component vs σ ≈ 20–21 km/s
  (error variance is < 1% of σ²: the deconvolution is almost trivial here).

## 2. veldist output vs raw stars, central HST apertures (VERIFIED)

Raw-star moments: per-aperture σ² = var − <e²>; intrinsic 4th moment m4 − 6σ²<e²> − 3<e⁴> (Gaussian errors).
Pack moments: from the normalised `PM_2dhist` with Sheppard −h²/12.

| R (") | N | σ1, σ2 pack | σ1, σ2 raw | κ1, κ2 pack | κ1, κ2 raw | stars off grid |
|---|---|---|---|---|---|---|
| 3.5 | 519 | 21.27, 21.33 | 21.20, 21.30 | −0.39, −0.38 | −0.38, −0.29 | 0 |
| 5.6 | 455 | 20.68, 20.87 | 20.61, 20.87 | −0.24, −0.29 | −0.01, −0.38 | 0 |
| 11.2 | 426 | 20.54, 20.22 | 20.42, 20.18 | −0.43, −0.44 | −0.50, −0.53 | 0 |
| 12.5 | 331 | 20.54, 20.79 | 20.82, 20.60 | −0.71, −0.50 | −0.87, −0.41 | 0 |
| 13.7 | 420 | 20.38, 19.91 | 20.32, 19.89 | −0.47, −0.46 | −0.36, −0.41 | 0 |

(Full table for all 43 apertures inside 40" in the scripts' output; agreement is the same throughout.)

Pooled raw-star rings (both components): R < 10": σ = 21.01, κ = −0.27 ± 0.07; 10–20": 20.25, −0.47 ± 0.03;
20–40": 19.75, −0.40 ± 0.02; 40–80": 19.00, −0.39 ± 0.01; 80–160": 17.55, −0.31 ± 0.01.

So the data veldist receives show only a mild central rise (≈ +0.8 km/s from 15" to 5") and a central kurtosis excess of
+0.2 ± 0.08 over the 10–20" ring. veldist passes both through unchanged.

## 3. Expected IMBH signature (INFERRED; simple model)

Spherical isotropic Jeans on the Paper 1 MGE (circularised), constant M/L fitted to the 30–120" rings, plus a point mass;
projected LOSVD = LOS mixture of local Gaussians (so κ below is the BH-induced *excess*, on top of whatever the
platykurtic local DF gives). The constant-M/L model does not fit the outer profile well, so use the *differences*:

| R (") | σ, M=0 | κ, M=0 | σ, 2e4 | κ, 2e4 | σ, 4.5e4 | κ, 4.5e4 |
|---|---|---|---|---|---|---|
| 2 | 18.33 | +0.07 | 20.25 | +0.67 | 22.41 | +2.49 |
| 3.5 | 18.34 | +0.07 | 19.87 | +0.30 | 21.63 | +1.25 |
| 5.6 | 18.36 | +0.07 | 19.57 | +0.15 | 20.98 | +0.65 |
| 12 | 18.46 | +0.06 | 19.18 | +0.06 | 20.04 | +0.21 |
| 15 | 18.51 | +0.06 | 19.10 | +0.06 | 19.81 | +0.16 |

Predicted σ(3.5") − σ(13"): −0.1 (no BH), +0.7 (2e4), +1.7 km/s (4.5e4). Observed (raw = pack): 21.25 − ~20.4 ≈
**+0.85 ± 0.65**. Per-aperture σ uncertainty from the pack is ±0.6 km/s (sd ln σ ≈ 0.03). The central σ gradient alone can
deliver only a few units of Δχ² between 0 and 4.5e4: the bulk σ profile has very little leverage, whatever the deconvolution.

Expected fraction of stars with 2D speed > 60 km/s in a 0–6" aperture: 0.57% (no BH), **3.1%** (4.5e4).

## 4. veldist injection–recovery at the central aperture (VERIFIED, small)

Real N = 519 and the real per-star covariances of the R = 3.5" aperture, production grid (23², ±82.8), production NUTS
settings. Truth A: Gaussian scale mixtures; truth B: the Jeans 4.5e4 projected LOSVD sampled over 0–6". Moments from 100
posterior draws per fit; truths are cell-integrated on the same grid.

| truth | on-grid truth σ, κ | prior | recovered σ ± sd | recovered κ ± sd | raw-star σ |
|---|---|---|---|---|---|
| Jeans M = 0 (2 reps) | 18.34, +0.07 | gg_core | 17.62 ± 0.36; 18.13 ± 0.41 | +0.17 ± 0.14; +0.03 ± 0.13 | 17.75; 18.27 |
| | | gaussian_core | 17.54; 18.08 | +0.03 ± 0.05; +0.01 ± 0.06 | |
| Jeans 4.5e4 (2 reps) | 20.98, **+0.42** | gg_core | 20.67 ± 0.46; 20.87 ± 0.53 | **+0.51 ± 0.14; +0.21 ± 0.12** | 20.70; 20.91 |
| | | gaussian_core | 20.58; 20.75 | **+0.14 ± 0.11; +0.03 ± 0.07** | |
| mixture κ=1.25 (1 rep) | 20.70, +0.16 | gg_core / gaussian_core | 20.44 / 20.41 | +0.23 ± 0.13 / +0.01 ± 0.05 | 20.53 |

Findings:
- **σ: no bias with either prior**; recovered σ equals the raw-star σ to ≤ 0.13 km/s; the scatter about the truth is sampling noise.
- **Kurtosis: gaussian_core suppresses it** (recovers ~0 when the truth is +0.42) and quotes over-tight errors (sd 0.05–0.07).
  **gg_core recovers it** (mean +0.36 vs +0.42, 2 reps). Production uses gg_core, so this suppression is not active in Paper 1.
  (Any older grid built on gaussian_core packs would have had it; I did not check which earlier grids used gaussian_core.)
- Wing mass (|v| > 50 km/s): gg_core 0.077/0.073 vs truth 0.074; gaussian_core 0.067/0.066 (−10%).

## 5. Grid truncation at ±82.8 km/s (VERIFIED numbers, INFERRED impact)

- For the Jeans 4.5e4 truth, 0.44% of stars fall off the grid (2–3 of 519 dropped by `_drop_off_grid_stars`); this cuts σ from
  21.57 to 20.98 km/s and the LOS-mixture κ from **+1.67 to +0.42**. The grid throws away most of the kurtosis signal.
- It is information loss, not a bias against the IMBH: DYNAMITE normalises the data histogram to 1 and scales by the aperture's
  projected mass, while the orbit histograms are binned on the same ±82.8 grid (`weight_solvers.py:2651–2690`); the mass a model
  puts off-grid gives a normalisation deficit ε ≈ 0.0044, i.e. χ² ≈ ε²N/1.9 ≈ 0.005 per aperture. Negligible.
- In the *real* pack it is moot: **0 stars** in the 7 central apertures have a component beyond ±82.8 km/s.
- MUSE: DYNAMITE zeroes the first/last orbit LOS bins (CRcut mimicry, `weight_solvers.py:2677–2686`); the data mass there is
  0.0000–0.0001 and there are no MUSE apertures inside 15", so χ² contribution = 0.0.

## 6. Weight of the central apertures in χ² (VERIFIED)

Fisher information on ln σ implied by each aperture's `PM_2dhist_sigma` (Gaussian perturbation on the pack grid):

| ring | apertures | stars | share of HST σ-information | pack info / ideal (4N) |
|---|---|---|---|---|
| R < 5" | 1 | 519 | 0.08% | 0.55 |
| 5–10" | 1 | 455 | 0.07% | 0.53 |
| 10–15" | 5 | 2,040 | 0.30% | 0.53 |
| 15–30" | 17 | 7,131 | 1.0% | 0.53 |
| 30–60" | 74 | 32,655 | 5.0% | 0.55 |
| 60–120" | 264 | 114,338 | 17.7% | 0.56 |
| > 120" | 1,044 | 453,683 | 75.8% | 0.60 |

The floor + posterior widths inflate σ-errors by ~1/√0.55 ≈ 1.35 **uniformly** (0.53 inside 30", 0.60 outside): no central
down-weighting beyond star counts. But by construction the sphere of influence holds **0.45%** of the HST σ-information (and
none of MUSE's). Any systematic at the 0.5% level in the outer 99.5% (σ_mc, regularisation, mass rows, sBH profile) can
overwhelm it. This is a design property of a bulk-χ² fit, not a veldist defect.

## 7. Lead outside this family: the HST membership/quality selection removes fast stars (VERIFIED counts, INFERRED cause)

`hst_hq_mask.npy` = `selection_hq_astrometry_and_membership == 1` (`addback_ell/rebuild_hst_veldist.py:15`). In
`astrometry.fits`, R < 10" (speeds relative to the hq median PM, 4.74047·5.494 km/s per mas/yr):

| subset | n | in hq mask | passing hst_pm_hq_flag | hq mask / hst_pm_hq_flag |
|---|---|---|---|---|
| speed < 40 km/s | 2,748 | 41% | 73.6% | **56%** |
| speed > 60, err < 3 km/s | 45 | 11% | 44% | |
| speed > 60, err < 3, hst_pm_hq_flag | 20 | 25% | 100% | **25%** |

Of the 20 well-measured, quality-flagged fast stars inside 10", only 5 survive; the 15 removed have speeds 60, 61, 62, 62, 63,
64, 65, 65, 65, 65, 71, 97, 114, 216, 426 km/s. At the slow-star retention rate one would expect ~11 kept (binomial p ≈ 0.005
for ≤ 5, INFERRED). The ten at 60–71 km/s are below the ~62 km/s central escape speed range quoted for the fast-star work and
are exactly the wing an IMBH populates. The hq sample inside 10" has 5/1,349 = 0.37% of stars above 60 km/s, below even the
no-BH Jeans expectation (0.57%) and far below 4.5e4 (≈3% at 0–6"). If the membership step uses PM (not checked: I did not find
its definition), it is clipping the IMBH wing before veldist sees the data. The negative κ everywhere (−0.3 to −0.5) may also
be partly a selection effect; I did not test that.

## 8. Recommended decisive tests (no orbit-library M/L reuse; solve-only where possible)

1. **Membership-blind central rebuild (cheapest, highest value).** Rebuild the HST apertures inside ~20" (9 apertures, ~6k stars)
   from `hst_pm_hq_flag` quality cuts only, with field contamination handled by a likelihood mixture (uniform/field component)
   rather than a PM cut; compare σ, κ and speed > 60 counts with §3. veldist 2D gg_core refit: ~20–30 s per aperture on 4 cores,
   **< 5 min**. Then a **solve-only** re-run (no new integration) of the best Cored IMBH-branch model and its no-IMBH partner
   on the existing Grid v3 libraries with only these apertures swapped, using dynamite-turbo's certified direct ADMM finish:
   ~25–50 min per solve (INFERRED from doc 11's ~25 min/solve; not timed for Grid v3), **~1–2 h for the pair on one node**.
   Report Δχ² against σ_mc.
2. **Model-independent star-level check (minutes).** Fit the raw central stars directly (σ(R) and κ(R), or the §3 Jeans family
   with M/L and M_BH free) with and without the membership cut. If the membership-blind sample moves the preferred mass toward
   4e4 while the hq sample stays near 1–2e4, the selection is the suppressor. **< 10 min, laptop-class.**
3. **Calibration of the central bins (optional, completeness).** Full injection–recovery of the Jeans 4.5e4 LOSVD in all 7
   central apertures × 20 reps, gg_core, plus one widened-grid variant (±125 km/s, same 7.2 km/s cells) to quantify the κ lost
   to truncation. ~140 fits × 25 s ≈ **1 h on 4 cores, ~10 min spread on a node**. Widening the grid in DYNAMITE itself needs new
   orbit histograms (integration with dprkn8 + DYNAMITE_PM_FLOAT32=1 + DYNAMITE_QGRID_LIGHT_ONLY=1); only worth it if test 1
   restores stars beyond 82.8 km/s.

## Not checked

- Positions of the central aperture's stars (I used 0–6" for the Jeans aperture average).
- The membership definition behind `selection_hq_astrometry_and_membership` (source: oMEGACat merged.parquet).
- Anisotropy, rotation and the sBH component in the expected signature (§3 is isotropic, no sBH, constant M/L).
- Gaia, RVS packs (irrelevant inside 15"); which earlier grids used gaussian_core packs.
- Only 1–2 simulation replicas per truth: the kurtosis-recovery statement for gg_core is indicative, not calibrated.
