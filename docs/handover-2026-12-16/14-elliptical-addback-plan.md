# 14 — Elliptical Gaia-DR4 mean-PM add-back for the HST pack (plan, 2026-12-17)

Status: plan only. Nothing in it has been run. It replaces the circular add-back used in every HST pack so far
(sanctioned: memory next-grid-sanctioned, "HST mean-PM add-back will be redone as elliptical rotation with Gaia DR4").
Principle: simplest model that is complete and true. The new field must contain the current one as a special
case (q = 1), so the change can be tested rather than assumed.

## 1. What is done now (read from the code)

- **Why an add-back exists.** The HST PMs (oMEGACat II, `astrometry.fits`, `pmra_corrected`/`pmdec_corrected`)
  are locally corrected relative PMs, so they carry no large-scale mean motion. Häberle+2024 measured the
  rotation by differencing absolute Gaia PMs and relative HST PMs for the 30,364 `gaia_hq_flag == 1` stars.
  After removing the bulk motion they took the median tangential component in 30″ rings, which gives 12 ring
  means, 21–341″ (`omegaCen/dynamite_dataprep/relative_pm/rotation_profile_data.py` re-derives this from the
  star-level data and asserts that it matches the table).
- **The current fit.** `omegaCen/HST_rotation/interpolate_1d_rotation_curve.ipynb` fits
  μ_T(r) = a r⁵ + … + e r to those 12 rings plus 20 Bianchini+2018 Gaia DR2 points (258–886″). It uses
  `curve_fit` with `absolute_sigma` off and discards `pcov`. Each star gets a circular field about pixel
  (15000, 15000) at 0.04″/px: `d_pmra = −μ_T sin α`, `d_pmdec = μ_T cos α`. The result is written to
  `rotation_corrected_proper_motions.fits`, row-aligned with `merged.parquet`.
- **How it enters the pack.** `omegaCen/dynamite_dataprep/hst_veldist.ipynb` (cell 4, `DS_PM_MODE=addback`) forms
  `pmra_rot = −pmra_corrected + d_pmra` and `pmdec_rot = pmdec_corrected + d_pmdec` in the repo's x-West frame.
  The sign quirk is deliberate: `d_pmra` was already sign-fixed against the x-West frame on 2026-08-06, and
  `pmra_corrected` was not. The notebook then rotates the PMs into pm1/pm2 about PA_KIN = 104.3°, rotating the
  error covariance with them (cell 16), runs veldist2d on a grid pinned at K = 23 and width 165.61 km/s (cell 18),
  and writes the pack in x-West (cell 31). `dynamite_frame.convert_datapack` is the single point where the pack
  is flipped to x-East.
- **Uncertainty.** `docs/addback-uncertainty.md` and `docs/hst-covariance-audit.md` give the median
  σ(v_add) as 0.07–0.15 km/s statistical, and 0.1–0.46 km/s with assumed Gaia systematics. The total cost of
  that covariance is 39–582 in −2 ln L over the 1,404 apertures, concentrated in 2 global modes. At R < 30″ it is
  0.2–1.3, under 1% of the IMBH signal.
- **What is wrong with it.**
  - It is circular, but ω Cen's rotation field is flattened: q′ ≈ 0.77 for the light, and an inclined rotator
    has a projected flow that is elliptical.
  - A circular field subtracted from an elliptical one leaves a residual at azimuthal order m = 2 in μ_R and
    μ_T. That residual is the four-lobed pinwheel pattern the user has seen.
  - The fit uses DR2/DR3-era Gaia, with no record of its covariance.
  - Caveat: the user attributed the pinwheel to *plotting* with a spherical assumption (06-gemini-timeline
    12-15 15:07). Both causes can be present at once. This plan tests the add-back cause; the plotting fix
    (ellipticity-aware maps, 07-priorities C) is separate, and the validation in §6 uses it.

## 2. Model

Work in the kinematic frame: X′ along the receding major axis at position angle PA_k, Y′ perpendicular to it,
with both measured in the file's own frame (§5). Define the elliptical radius m = √(X′² + Y′²/q_k²). The mean
PM field is

    μ(X′, Y′) = Ω(m) · (−Y′/q_k, q_k X′),      Ω(m) = V(m)/m.

- **Physical form.** For a thin rotator with circular speed V(R) inclined at i, the projected velocity at the
  projected point (R cos φ, R cos i sin φ) is V·(−sin φ, cos i cos φ). That equals this form exactly with
  q_k = cos i: the flow is tangent to the projected ellipses.
- **The current model is nested.** At q_k = 1 the field reduces exactly to μ = V(R)·t̂, the circular add-back.
  So Δχ² between q_k free and q_k = 1 is a clean test.
- **Free parameters.**
  - V(m): the same 5-coefficient odd/even polynomial as now. A cubic B-spline with about 6 knots on
    0–420″ is the fallback if the polynomial residuals show structure.
  - q_k and PA_k: one global value each.
  - Bulk offset (2 numbers).
  - Nothing else. No m = 0 radial term is added back: the DYNAMITE model has no net expansion. Fit one as a
    nuisance and check that it is consistent with zero once the perspective term is removed.
- **What is not included.** A thick, radially varying flattening would make q_k depend on m. Allow that only if
  the residuals demand it, and then as one linear slope in q_k(m).

## 3. Fit

- **Data.**
  - Cross-match the HST stars with Gaia DR4. DR3 IDs differ from DR4 IDs, so use the official DR3→DR4
    neighbourhood table, or a 30 mas positional match tested for duplicates.
  - Per star: Δμ = μ_DR4 − μ_HST,rel. The star's own peculiar velocity cancels in the difference, which leaves
    the mean field plus measurement noise. This removes the ~15 km/s intrinsic dispersion from the fit, and is
    why star-level fitting beats both ring medians and raw DR4 PMs.
  - Quality cuts: DR4 astrometric quality cuts (RUWE-type) and the HST `gaia_hq_flag` analogue. **No blending
    cut for astrometry** (memory wcen-dr4-mge-before-exact).
  - The fit field is R ≤ 420″: the HST footprint, which reaches 377″, plus a margin. The Bianchini anchor
    points are not needed, because the field only has to be right inside the HST footprint.
- **Where it runs.** All DR4 work runs on the node (memory gc-work-on-nodes). Read DR4 from the S3/DuckDB bulk
  parquet (`gaia_bulk.py`) and fall back to the archive with login only if needed. The HST catalogue is
  published, so copy it to the node.
- **Perspective and bulk** must match the gaia_pm pack exactly: subtract the same DR4 bulk vector
  (−3.2490, −6.7217) mas/yr and the same analytic perspective expansion term from μ_DR4 before differencing.
  Otherwise the HST and Gaia packs would sit in different frames.
- **Likelihood.** Per star, use a Gaussian with covariance C = C_DR4 (including the pmra–pmdec correlation) +
  C_HST + s²·I, where s is one free jitter that absorbs DR4 crowding systematics. Fit by maximum likelihood,
  then take the Laplace/Fisher covariance with `absolute_sigma=True` in spirit. Save `popt`, `pcov`, s and
  the code hash in the output file.
- **Possible issue with the local correction.** If the local corrections remove mean motion on their kernel
  scale, then Δμ is the true field filtered at that scale. Check the kernel size in Häberle+2024 before trusting
  any structure finer than it.

## 4. Uncertainties

- **Statistical.** Propagate pcov to each aperture's σ(v_add) and the mode costs with the existing
  `experiments/fitstat/work/addback_unc.py` machinery (the S1 scenario).
- **Systematic.** Keep the S2–S4 envelope (DR4 spatially correlated PM systematics at 0.010–0.026 mas/yr; the
  DR4 value is an assumption, to be updated from the DR4 documentation). Report it in the paper as an envelope.
- **IMBH.** The R < 30″ cost was ≤ 1.3 against a signal of about 200 under the circular fit. If the new pcov
  keeps it under 1%, do not put it in χ². The Woodbury/rank-r marginalisation in hst-covariance-audit.md §2 stays
  optional (paper 2).
- **Sensitivity.** Build two extra packs shifted by ±1σ along the leading covariance mode, and solve the best
  model on each. Run this only if the outer anisotropy or rotation result is quoted with an error budget.

## 5. Frames (veldist CLAUDE.md; dynamite_frame.py is the authority)

- **Fitting frame.** Fit in the catalogue's native sky components: pmra East-positive, pmdec North-positive,
  positions in arcsec about the adopted centre. Write a new file, `addback_ell_dr4.fits`, row-aligned with
  `merged.parquet`, with explicitly named columns: `d_pmx_west`, `d_pmy_north` (x-West, which is what
  hst_veldist consumes), `d_pmra_east`, `d_pmdec_north`, plus `m`, `model_version`, and `popt`/`pcov` in the
  metadata. Do not reuse the ambiguous name `d_pmra`.
- **The pixel frame is pinned by a regression gate, not by reasoning.** At q_k = 1 and PA_k arbitrary, with the
  *old* polynomial coefficients, the new code must reproduce the old `d_pmra`/`d_pmdec` columns to round-off.
  That fixes the oMEGACat pixel axis directions and the `−pmra_corrected + d_pmra` quirk in one test.
- **The only flip.** hst_veldist stays x-West. The East/West mirror happens only in `convert_datapack`, which
  also rewrites `angle_deg` (x-West 165.7° → x-East 14.3°) and mirrors pm2. Nothing else flips anything.
- **Sign tests.**
  - μ_T,West > 0 (+0.27 mas/yr beyond 150″), as in rotation_profile_data.py.
  - The van de Ven+06 LOS–PM correlation sign.
  - After conversion, `check_datapack` must pass, with μ_T and the LOS dipole agreeing *simultaneously*: that is
    the only frame check sensitive to parity.
- **PA_k is a fitted output.** It does not replace PA_KIN = 104.3° as the pm1/pm2 projection axis. That axis
  only labels the aperture frame and must stay fixed, so that the pack geometry does not change.

## 6. What changes in the HST pack

- **What changes.** Only the per-star add-back. In hst_veldist cell 4, `rot` reads `addback_ell_dr4.fits`, and
  `pmra_rot = −pmra_corrected + d_pmx_west`, `pmdec_rot = pmdec_corrected + d_pmy_north`. The covariance
  rotation is unchanged, because the add-back carries no per-star error in the pack.
- **What stays the same.**
  - Spatial bins, `*_bins.dat` and `*_aperture.dat`: assert byte-identical.
  - The velocity grid: K = 23, width 165.61 km/s.
  - Sharpening, star selection, the error model and PA_KIN.
- **Provenance first.** Identify which notebook/version produced the production pack
  `dr4std/grid/input/NGC5139_dr4grid_xeast/hst_veldist_pm_2dhist.npz` (dated Nov 17, `PM_star_sharpened=True`;
  candidates are hst_veldist.ipynb and the `hst_veldist_refit_2026110x` notebooks). Rebuild with exactly that
  pipeline, so that old and new packs differ *only* in the add-back. Before swapping in the new add-back,
  rebuild once with the old add-back and confirm it reproduces the production npz. That is the reproduction gate.
- **Refit.** veldist2d on 1,404 bins is a node job. I did not check its footprint: take it from the previous
  refit's log.
- **Diff.** Compare old and new per bin: Δ⟨pm1⟩ and Δ⟨pm2⟩ (expected to be ≲ 0.3–1 km/s, sub-cell), and
  dispersions unchanged within errors.
- **Hand-off.** Replace the three `hst_veldist_*` symlinks in `dr4std/grid_v3/input/` with the new files, as the
  README there says.

## 7. Validation (in order; each step is a gate)

1. **Regression:** the q_k = 1 limit reproduces the current add-back to round-off (§5).
2. **Recovery on mocks:** take the real positions and errors, inject the fitted field and a circular one, and
   refit 100 times. q_k, PA_k and V(m) must be unbiased, and pcov coverage must be about 68%.
3. **Model comparison on the data:** compute Δ(−2 ln L) for q_k free vs q_k = 1, and spatial k-fold held-out
   likelihood. Adopt the elliptical field only if it wins out of sample. If it does not, keep the circular field
   refit to DR4 (same code, q_k = 1); that still delivers the DR4 and covariance hygiene.
4. **Pinwheel test:** make ellipticity-aware residual maps of Δμ − model (μ_R and μ_T in elliptical coordinates,
   per 07-priorities C) for both models. The m = 2 Fourier amplitude of the residual must drop to its noise
   level under the elliptical model. Do the same for the DYNAMITE best-model residual maps before and after.
5. **Physical sanity:** q_k against cos i ≈ 0.72 (i = 43.9°, Häberle+24, vdV06), and against the photometric
   q′ ≈ 0.77. PA_k against 104.3°. A discrepancy is a finding, not something to tune away.
6. **Frame:** the §5 sign tests and `check_datapack` all pass.
7. **Cross-pack consistency:** in the 300–380″ overlap, the mean PM of the new HST pack must agree with the
   gaia_pm pack within errors. This is the real purpose of the add-back: putting HST on Gaia's absolute frame.
   The mean μ_R must be ≈ 0 in both.
8. **DYNAMITE:** re-solve the best grid model and the audit_reg pair (low/high M_BH) on the new pack. Report the
   HST Δχ² and the change in Δχ²_IMBH against σ_Δ. That is ≈ 240 if the reported at-optimum seed noise of ~170 per model holds, which I have not verified; the older record gives 0.7–4k (see the grid_v3 README). Report
   the change; do not tune on it.

## 8. Effort and order

1. Cross-match and Δμ table on the node: hours, light.
2. Fit, mock recovery and model comparison: a few hours, single node, small memory.
3. veldist2d HST refit: one node job, footprint from the previous refit.
4. DYNAMITE checks (7.8): 3 model solves, ~45 min each at production settings.

This all happens before Grid v3 launches. It does not block audit_reg or the κ calibration, which use the
current pack.

Not checked in writing this plan: the oMEGACat local-correction kernel scale; the DR4 systematics level; the
script that produced the production HST npz; the veldist2d refit cost.
