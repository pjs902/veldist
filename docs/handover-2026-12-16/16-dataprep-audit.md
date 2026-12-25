# 16 — Data-preparation audit for the paper-1 omega Cen DYNAMITE pack (2026-12-17)

Scope: everything that produces the DYNAMITE input pack used by the dr4std grid:
node `$W/dr4std/grid/input/NGC5139_dr4grid_xeast/` (W = /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat), config
`$W/dr4std/grid/config_turbo_v3.yaml`, and the omegaCen/veldist code that built it. The audit is read-only. All numbers were
measured on the actual pack files on astro-node-13, using scripts in `$W/tmp/dataprep_audit/s1..s9.py` (1 core, under a minute each).
Nothing was launched, nothing was committed, and no raw DR4 data was moved.

## Verdict

The pack is mostly sound. The frames are right end to end, and the probability-mass invariant holds. There are two real errors, both
on the line-of-sight side, and a handful of provenance and hygiene fixes. None of them touches the HST-dominated IMBH signal much: HST is
89% of kinchi2 (best model 012_002: set1 = 493,099 of 553,258). They do matter for the outer rotation, the inclination and the LOS data.

- **WRONG 1 — LOS perspective rotation is removed from only one of the three LOS sets.** LVM uses `vlos_corr`. I verified that it
  contains the term: slope 1.000 against my prediction, rms residual 0.005 km/s. RVS and MUSE subtract only a median systemic velocity.
  The uncorrected term in the RVS pack is −1.69 to +2.07 km/s (rms 1.00) per bin. Bin mean velocities span ±6 km/s, and their errors
  are roughly 1 km/s (my σ/√N estimate). The term is a dipole along the bulk-PM direction, PA ≈ 206°, which is only about 12° from the
  minor axis (194.3°), so it imitates a twisted or misaligned rotation axis. In MUSE the term is ±0.3 km/s. It is a correctness
  and systematics error, but its chi2 cost is small: about (δ/σ_v̄)² ≈ 1 per bin, so roughly 18 for RVS and roughly 2 for MUSE.
  It does not explain the RVS excess (1,386 against about 468 expected).
- **WRONG 2 — the LVM error model.** LVM gives χ² = 1887 for 107 v-constraints (17.6 per bin, against about 1 expected). The
  residual rms is 2.75 km/s, against a median dv of 0.63 km/s.
- **Overlap with RVS (a decision).** Every LVM bin lies on G_RVS ≤ 14 RVS stars: the median ratio of RVS count to LVM `Nstars` is
  2.07, counted on the full 2,440-star keep sample. Inside the pack, the overlap is 69–71 LVM bins (those overlapping active RVS
  pixels, 362–916″) and 11 RVS bins holding 1,114 of the 1,554 pack stars. That LVM light in these bins comes from the same giants
  RVS measures is a likely inference, not a measurement. The test is the RVS flux share of each LVM bin.
- **FIX:**
  - BayesLOSVD data (MUSE, RVS) are not renormalised before the chi2. PM histograms are (`dynamite/kinematics.py:2056` →
    `:2098-2116`). BayesLOSVD passes the raw `losvd` (`kinematics.py:1944`), which is scaled by the aperture's projected mass
    (`weight_solvers.py:2674`); the per-aperture sums are 0.984–0.996 (MUSE) and 0.963–0.992 (RVS). The impact is negligible: the
    chi2 distance between raw and renormalised data is 5.2 for MUSE over 3,486 cells and 1.2 for RVS over 468 cells. Normalise in the
    writer anyway, for consistency.
  - The grid MGE is the `dr4_floor2` variant, not the adopted numdens product, and its header text is stale. The science impact is
    nil: L(<R) agrees within 0.1% at every radius.
  - `map.ipynb` still writes LVM PSF = 1.0. The grid_v3 copy was patched by hand.
  - The sBH MGE metadata says it was made at 5.43 kpc.
  - The pack directory holds 9 files the config does not read, and there is no manifest.
  - Docs 14 and `addback-uncertainty.md` cite 1,404 HST apertures; the pack has 1,406.
- **OK, verified:**
  - angle_deg = 14.3 in all five apertures.
  - pm2 is mirrored and pm1 is not.
  - The per-star rows (`PM_star_cell`) are mirror-consistent with the histograms: the star-weighted mean cell index correlates with the
    histogram mean at r = 1.000 on both axes, for HST and Gaia.
  - PSF is 0 for HST and Gaia (code default), and for MUSE and RVS.
  - The centre is AvdM10 for HST, Gaia, RVS and MUSE (`centre.py:13`). LVM agrees to 0.1″.
  - The distance is 5.494 kpc in the config, `centre.py:14` and `calibration2d.py:42`.
  - The HST/Gaia footprint overlap is negligible: about 77 of 30,035 Gaia stars.
  - The edge-cell mass is ≤ 4e-4.
  - DYNAMITE renormalises PM histograms to 1 (`dynamite/kinematics.py:2056`, `:2098-2116`). BayesLOSVD is not renormalised
    (see FIX); `:1845` only affects the moments.
  - The HST pack's implied σ, using cell masses with Sheppard −h²/12, matches the per-bin posterior σ at a ratio of 0.9968
    (p16–p84 0.994–0.999), flat with radius.
  - The even RVS velocity grid (26 bins) is safe, because the orblib is regridded onto the data's own edges (`cdf_regrid_matrix`,
    `kinematics.py:~1871`).

## Grid-v2 data checklist (ordered; each item has an owner-ready step and a test)

1. **One pack builder and one pack checker** (do this first; every later item adds an assert).
   - Step: turn `$W/dr4std/mkpack_grid.py` into `build_pack_v2.py`. It should copy only the files the config reads, write
     `MANIFEST.ecsv` (file, md5, source path, producing script and commit), and stamp the provenance into each ecsv meta.
   - Drop the unused files: `gaia_veldist_pm_2dhist_v4hist.npz` (the old DR3 149-bin pack), `hst_veldist_pm_2dhist_unsharpened.npz`,
     `veldist_kinematics_v4.ecsv`, `veldist_gh_kinematics.ecsv`, `rvs_*_all24*.bak` and `mge_dark_remnants_compact_nnls.txt`.
     Keep the `_stars.npz` and `PM_star_*` arrays only if the paper-2 track needs them.
   - Test: `check_pack_v2.py` asserts all of the following.
     - Every aperture has angle_deg = 14.3.
     - Every set has PSF = 0, including LVM.
     - Every PM grid is odd and square.
     - Meta `nbins` equals the number of bins in `bins.dat`, and IDs are contiguous from 1.
     - `nstarbin` sums match the builder's star counts.
     - Per-star rows pass the parity check above (correlation > 0.99).
     - Every LOS set carries `meta['perspective_corrected'] = True`.
     - Every LOSVD row sums to 1 to within 1e-6.
     - The MGE md5 equals the canonical file's md5.
     - No file in the directory is missing from the manifest.
2. **Perspective-correct RVS and MUSE per star, before veldist (WRONG 1).**
   - Step: add one shared function, Δv_los = 4.74047·D·(μ_α*·ξ + μ_δ·η). ξ must be East-positive: the notebooks' `x_cart` is
     West-positive, so use ξ = −x_cart/206265 and η = y_cart/206265 (radians about the AvdM10 centre),
     μ = (−3.2490, −6.7217) mas/yr (the same bulk vector as the Gaia pack) and D = 5.494 kpc. Subtract it from `RVel` before the
     median-systemic step:
     - RVS: `gaia_dr4_rvs_veldist.ipynb`, cell 6 (`cluster_v = np.median(...)`).
     - MUSE: `muse_veldist_refit_20261031.ipynb`, the cell-6 equivalent.
   - Refit both sets. RVS is 18 bins and MUSE 166 bins, a short node job.
   - Unit test: on `LVM/combined_map/rotation_map_combined.fits` the function must reproduce `vlos − vlos_corr` (measured here: slope
     1.000 (LVM) and 0.998 (MUSE), rms 0.005 km/s).
   - Science test: re-solve the best model on the corrected pack and report Δχ² for RVS (currently 1,386 over 468 cells) and for MUSE
     (4,434 over 3,486 cells). Expect a small drop, about 18 for RVS and about 2 for MUSE. The fix is for correctness, not chi2.
3. **LVM: decide on the overlap, then fix the error model (WRONG 2).** The decision is the user's; see Open decisions §3.
   - Whatever is kept, derive the shot-noise term from data rather than tuning it.
   - Step: compute the per-bin mean-velocity scatter expected from finite stars, σ_shot = σ_LOS(r)·√(ΣL_i²)/ΣL_i, using the stars
     in each LVM bin. Take σ_LOS from `lvm_sigma_basis.py` and L_i from the photometric catalogue. Then use
     dv_eff = √(dv² + σ_shot²).
   - Do not adopt Gemini's 5.4 km/s/√N: it implies N_eff ≈ 5N, but N_eff ≤ N by definition, so `N` is not the effective number of
     stars, or 5.4 is a fit to the model.
   - Test 1: on the best model, regress residual² − dv² on 1/N_eff. The slope should match σ_LOS² within its error and the intercept
     should be about 0.
   - Test 2: LVM χ²/bin should be about 1 as a check, not a target.
   - Also fix the source: `LVM/combined_map/map.ipynb` cell 10 writes `kins.meta['PSF'] = {'sigma': [1.0]...}`. Change it to 0.0, or a
     regenerated file brings the error back. h3–h6 = 0 ± 0.5 and dsigma = 100 are inert at `number_GH: 2` (config line 188). Keep them,
     but say so in the metadata.
4. **MGE: one canonical file.**
   - Step: decide whether `inv/mge/numdens_mge/products/dr4_floor2/mge_dr4_floor2.ecsv` (the grid file: the DR4 refit plus the D67 2″
     inner floor) or `numdens/mge/products/mge_direct_refit.ecsv` (the adopted file, with a 0.83″ inner Gaussian) is canonical.
   - Install it in `numdens/mge/products/` with a fresh header. The current grid header says "FINAL, frozen 2026-10-28" and
     "Gaia DR3 members", which is not what the numbers are.
   - Test: md5 in the pack manifest, plus an L(<R) comparison table (measured: ratios 0.9993–1.0011 for R = 2–3000″).
5. **HST elliptical add-back** (doc 14): run as planned, with the amendments in the doc-14 review section below.
   - Test: doc 14 gates 1–8, plus checker item 1.
6. **LOS systemic** (IMPROVE, cheap): see the MUSE and RVS findings. Bundle it with item 2 so the LOS sets are refit only once.
7. **Re-solve and diff.**
   - Step: solve the best model and the audit_reg pair on the v2 pack (old pack: 553,257.75 kinchi2 for 012_002).
   - Report Δχ² per set against σ_mc ≈ 170 per model (rerun_top seed 4243).
   - This is a diff for the record, not a tuning loop.

## Findings by dataset (severity: WRONG > FIX > IMPROVE > OK)

### Cross-cutting

| sev | finding | evidence |
|---|---|---|
| decision | Likely LVM–RVS double counting over 362–916″ (see LVM). | s3, s9 |
| FIX | BayesLOSVD (MUSE, RVS) data are not renormalised. PM is (`kinematics.py:2056`). The raw `losvd` goes in at `kinematics.py:1944` and is scaled by the projected mass at `weight_solvers.py:2674`. Sums are 0.984–0.996 (MUSE) and 0.963–0.992 (RVS). The chi2 distance between raw and renormalised data is 5.2 and 1.2, so the impact is negligible. Normalise in the writer. | s10; code read |
| FIX | LVM PSF = 1.0 in the grid pack. `grid_v3/input/lvm_kins.ecsv` is already 0.0 (another agent, 01:27), but the generator `map.ipynb` cell 10 still writes 1.0. | s1; grid_v3 README |
| FIX | The MGE header states its centre as "AvdM10: RA 201.6970988, Dec −47.4794533", which is 0.65″ E and 0.42″ N of `centre.py` (0.77″ total). It is either mislabelled or the density profile used another centre. The impact is nil for σ ≥ 2″ round inner Gaussians, but the header must be true. | `mge.ecsv` meta |
| FIX | The sBH MGE `mge_sbh_cmc5e3.ecsv` says "made at 5.43 kpc, used at 5.494". Surface density in M☉/pc² was carried over with σ fixed in arcsec, so the physical sBH mass is about 2.4% higher than intended. That is absorbed by the free mscale (±0.3 dex) but should be stated or re-derived. | meta |
| FIX | Pack hygiene: 9 unread files sit in the input directory (listed in checklist item 1); there is no manifest; `MUSE veldist_kinematics.ecsv` differs from `_v4` (Δv ≤ 0.054 km/s, Δlosvd ≤ 0.0016). It is probably a 2026-11-17 MCMC re-realisation from `export_stars_gaia_muse.py --muse-refit` (inferred from timestamps). That is fine, but it should be recorded. | s1, s7 |
| IMPROVE | Tracer mass mismatch. HST reaches about 0.6 M☉ MS stars; Gaia and RVS are bright giants (about 0.8). With η = 0.06 (`kinematics_cut.py:13`), σ differs by (0.75)^-0.06 = 1.7% between the samples, which a single-tracer model cannot absorb. State it as a systematic; do not model it in paper 1. | arithmetic |
| OK | Frame. All five apertures have angle_deg 14.3 = PA_KIN − 90 (x-East). Positions are sky-aligned and the angle carries PA. The x-East conversion happens only in `dynamite_frame.convert_datapack` (04-siblings §3 checked the DR4 packs). | s1: the five `*_aperture.dat` files |
| OK | Per-star rows mirror with the histograms. | s3: cell = i1·K + i2; corr(star mean index, hist mean index) = 1.000 on both axes, HST and Gaia; the transposed layout gives −0.01 |
| OK | Probability mass. Writers store per-cell marginal medians of the cell-corrected draws (`veldist2d.py:996-1000`); DYNAMITE renormalises per aperture. HST implied σ matches the posterior at 0.9968 [0.994, 0.999]. | s8 (with −h²/12 for cell masses) |
| OK | PSF. ProperMotions defaults to 0 when no meta is present (`dynamite/data.py:103-108`). MUSE and RVS meta have 0. | s1 |
| OK | Centre. `centre.py:13` AvdM10 (201.696833, −47.479569) is used by HST (re-projected; p99 offset vs the pixel frame < 0.05″), Gaia, RVS and MUSE. LVM `dx/dy` agree with AvdM10 to a median of 0.004″/0.106″ (p99 1.0/1.3″). | notebooks; s5 |
| OK | Distance. 5.494 kpc in config `distMPc: 0.005494` (line 3), `centre.py:14`, `calibration2d.py:42` (K = 26.044 km/s per mas/yr) and the Gaia perspective term. | grep |
| OK | Footprints. Gaia active pixels start at r = 289″ and HST ends at 347″ (19 of 9,181 Gaia pixels inside HST, about 77 stars). MUSE sits inside HST (LOS vs PM, so no double counting). LVM vs MUSE: 35 pixels at the hull edge. | s3 |

### HST PM (oMEGACat II + circular add-back)

| sev | finding | evidence |
|---|---|---|
| FIX | The add-back is circular (V(R) polynomial, DR2/DR3-era Gaia, pcov discarded). This is the planned elliptical DR4 replacement (doc 14). | doc 14 §1 |
| FIX (doc) | `docs/addback-uncertainty.md` and doc 14 quote 1,404 apertures and N = 605,648; the production pack has 1,406 and 610,822. Rerun `addback_unc.py` on the production npz when the new add-back exists. | s2 |
| OK | Provenance found. The grid `hst_veldist_pm_2dhist.npz` PM_2dhist, PM_2dhist_sigma and nstarbin are bit-identical to `omegaCen/dynamite_dataprep/NGC5139_addback_input_xeast/hst_veldist_pm_2dhist.npz` (max Δ = 0), and the bins.dat md5 matches (4bd6...). The producer is `hst_veldist.ipynb` (identical source to `hst_veldist_refit_20261105.ipynb`), followed by assemble + convert + the per-star rows (`prod/input/NGC5139_perstar_xeast`). 1,406 apertures, 610,822 stars, K = 23, width 165.61 km/s, h = 7.20 km/s. | s3 |
| OK | Selection: `selection_hq_astrometry_and_membership == 1`. Errors: diagonal `pmra/pmdec_corrected_err`, rotated into pm1/pm2 with the full covariance. err/σ ≈ 0.13, so a 20% error-scale mistake moves σ by under 1%. | hst_veldist cell 4/16 |
| OK | Best-model data and model rings agree (doc 08 diagnostics: v_T data −6.39 vs model −6.79 km/s median). The residual pinwheel is the add-back question, not prep. | `best_012_002_fitstats.json` |

### Gaia DR4 PM (in300 pack)

| sev | finding | evidence |
|---|---|---|
| decision | `blended == 0` is applied (`kinematics_cut.py:43`). The memory rule is "no DR4 blending cut on the astrometric/density counts". The `blended` column is an astrometric-solution flag (blended transits used), not the XP C* criterion. It is probably compatible, but the user should confirm. I did not quantify how many stars it removes: the DR4 source table is not on the node, and I did not move it. | memory, code |
| IMPROVE | The error scale s is the dominant DR4 systematic. Moving it by ±20% moves σ_R by about ∓2.5% at 0.5–2′ and about ∓1% at 5–12′ (`results/kinematics_cut/kin_cut.md`, sensitivity table). Quote it as a systematic, or carry a ±1σ s pack through one best-model solve. | kin_cut.md |
| IMPROVE | DR4 spatially correlated PM systematics (about 0.01–0.03 mas/yr, i.e. 0.26–0.78 km/s) are not in the error budget. They are comparable to a bin's mean-PM error (σ/√N ≈ 10/√435 ≈ 0.5 km/s). They affect mean-flow (rotation) bins, not σ. State as an envelope, as doc 14 §4 does. | arithmetic |
| OK | DR4 handling is careful and documented: membership v3 P > 0.9; quality cuts unreliable_astrometry, RUWE < 1.4, ipd_frac_multi_peak ≤ 10, blended == 0, visibility_periods ≥ 10, no NSS/SEA (`kinematics_cut.py:43`); Haeberle+25 error cut s·e < 0.5σ (`:46`); CF Table C.1 bias (`veldist_input.py:17`); per-origin error scale s (CF 1.12, AGIS s(R) with a flat value beyond 22′, `:18`, `kinematics_cut.py:31-34`); full pmra/pmdec covariance through the Jacobian and the PA rotation; DR4 bulk PM (−3.2490, −6.7217); perspective expansion with v_sys = 232.9 and D = 5.494 (notebook cells 24–27); and a moment gate asserting within 5% of the kinematics_cut profile. | code |
| OK | in300: stars at r < 300″ dropped, bins that lost stars re-solved, bins with < 100 stars dropped (`relative_pm/dr4_inner300.py`). Result: 69 bins, 30,035 stars, K = 27, h = 4.13 km/s, 127–637 stars per bin. Per-aperture sums 0.949–0.990 (renormalised downstream). Best-model χ² 53,329 over 50,301 cells (1.06 per cell). | s1, s2 |
| OK | 71 vs 69 bins (04-siblings open item): the pack has 69 bins in bins.dat, npz and meta alike. The local addback_dr4 Gaia `bins.dat` has the same md5 (b92c78...), so the "71" log line (12-03 11:40) must predate a rewrite of that file (mtime 15:44). That is inferred, not shown. | s2, md5 |

### Gaia DR4 RVS (LOS)

| sev | finding | evidence |
|---|---|---|
| WRONG | No LOS perspective-rotation correction. Systemic = median only (`gaia_dr4_rvs_veldist.ipynb` cell 6). The term is −1.69 to +2.07 km/s per bin (rms 1.00) against bin v of ±6 km/s. Checklist item 2. | s3 |
| FIX (decision) | `mkpack_grid.py:14` keeps RVS bins with centre R ≥ 360″ (18 of 24; 1,554 stars), which removes the MUSE overlap but not the LVM overlap. See LVM. | node script |
| IMPROVE | RVS has the worst histogram χ² (2.96 per cell, 1,386 over 18 × 26 cells, about 77 per bin against about 26 expected). The perspective term explains only about 18 and normalisation only 1.2. Suspects: the per-cell residual pattern (tail cells with floored `dlosvd` against the core), the smallest bin (bin_flux 18), and the median systemic. Look at per-cell residuals before touching the grid or prior. | fitstats; s10 |
| IMPROVE | Only 7 MUSE–RVS pairs (offset −5.87 km/s, robust z-sd 3.0). Zero points are not tied across LOS sets; each set removes its own median, and `center_v_systemic` is never called in DYNAMITE, so the prep median is final. See MUSE. | summary.txt; grep |
| OK | Error model: e = √((f·e_raw)² + 0.112²), with f per G_RVS bin calibrated on 1,379 APOGEE pairs (f = 1.74 at G_RVS 8–11, about 1.0 at 11–14); zero point −0.12 ± 0.05 km/s; 216 RV-variables and 143 aliases/outliers removed; G_RVS ≤ 14; 2,440 stars kept (`rvs_veldist_input.py`, `results/rvs_veldist/summary.txt`). | summary.txt |
| OK | The 26-bin (even) velocity grid is safe: DYNAMITE regrids the odd, 0-centred orblib onto the data edges (`kinematics.py:1785-1880`). | code read |

### MUSE (1D veldist)

| sev | finding | evidence |
|---|---|---|
| WRONG (small) | No perspective correction (±0.3 km/s, rms 0.12), so MUSE is inconsistent with LVM, which is corrected. Fix together with RVS. | s3 |
| IMPROVE | The systemic is the median of star velocities (`muse_veldist_refit_20261031.ipynb` cell 6). With rotation and asymmetric coverage, the median is a biased systemic. Replace it with a per-dataset fit of v_sys plus a rotation term on the same stars, or tie all LOS sets to APOGEE (RVS is already in the APOGEE frame). Test: the flux-weighted mean v of the pack bins should be 0 ± its error (currently median bin v = −0.31 MUSE, +0.66 RVS, −0.23 LVM). | s2 |
| IMPROVE | `e_RVel` is used raw (no inflation or validation in this notebook). err/σ ≈ 0.39, so a 10% error-scale mistake moves σ by about 1.5%. Cheap check: the repeat-measurement or APOGEE z-spread for HQ LOS stars. | notebook |
| OK | 166 bins, 83–253 stars, 21 cells at 8.02 km/s, `gaussian_core` prior, sums 0.984–0.996. Best-model χ² 4,434 over 3,486 cells (1.27 per cell). | s2, fitstats |

### LVM (pPXF v only)

| sev | finding | evidence |
|---|---|---|
| WRONG | The errors are too small for the data scatter: χ² 1,887 over 107 bins (17.6 per bin); residual rms 2.75 vs median dv 0.63 km/s. A shot-noise term is missing. Checklist item 3, with a derived σ_shot. | fitstats; s2 |
| FIX | `Nstars` (1–86, median 6) is undefined. It is the `N` column of `rotation_map_combined.fits`, which has no header documentation, and the RVS counts exceed it. Ask the LVM data owner what N is before using it in any error formula. | s4, s9 |
| decision | Likely double counting with RVS. Every LVM bin lies on RVS keep stars (median 2.07 per `Nstars`, full keep sample). 71 of 107 bin centres are at r ≥ 362″ and 69 bins overlap active RVS pixels in the pack. "Same giants" is an inference; the test is the RVS flux share per LVM bin. | s9, s7, s3 |
| OK | Perspective corrected (`vlos_corr`). x-West intermediate with angle 165.7, converted to 14.3; dipole-angle guard in cell 10. sigma = `sigma_basis(r)` (a smooth MUSE plus archival fit, 10.2–13.4 km/s) as the GH basis width, dsigma = 100, so with `number_GH: 2` only v constrains the fit. The older packs' placeholder sigma = 20 is gone. | map.ipynb, s2, s7 |

### MGE

| sev | finding | evidence |
|---|---|---|
| FIX | The grid uses `mge_dr4_floor2.ecsv` (`mkpack_grid.py:9`; built 12-09 by `inv/mge/job_a_floor2.sh`: the DR4 refit plus the D67 σ ≥ 2″ floor, outer six frozen at the adopted DR4 values). The adopted product `numdens/mge/products/mge_direct_refit.ecsv` (12-04) has a 0.83″ Gaussian. L(<R) ratio is 0.9993 at 2″, 1.0011 at 5″, and 1.0000 beyond 50″. No science impact; it is a provenance item. The flattest q is 0.766 = cos 40° (the i_min floor), consistent with the config's q range 0.2–0.75. | s1, s3, node logs |
| FIX | The header is copied from the 2026-10-28 DR3 file ("FINAL, frozen 2026-10-28", "Gaia DR3 members", git "unknown"), and the centre label is wrong (above). | s2 |

## Review of 14-elliptical-addback-plan.md

The plan is sound and minimal. It contains the current field (q = 1) as a nested model and pins the pixel frame with a regression gate.
Amendments:

1. **Provenance (§6) is answered.** The production HST hist and σ are bit-identical to `NGC5139_addback_input_xeast/hst_veldist_pm_2dhist.npz`
   (1,406 apertures), with only the per-star rows added. The reproduction gate target is that file. The producer is `hst_veldist.ipynb`
   with `DS_PM_MODE=addback` (identical source to `_refit_20261105`).
2. **Fix the counts.** It is 1,406 apertures and 610,822 stars, not 1,404 and 605,648 (§1, §6).
3. **§7.7 cross-pack test is underpowered.** Only 19 Gaia pixels (about 77 stars, in 4 bins) fall inside active HST pixels. Compare at
   star level instead: Δμ between DR4 and the new HST field for cross-matched stars at 250–347″, with the same bulk and perspective
   handling as the Gaia pack.
4. **§3 perspective.** Right for the PMs. Note that the LOS sets need the separate LOS perspective term (checklist item 2). Keep one
   shared module for both, so the bulk vector and distance cannot drift apart.
5. **§2 model form.** I checked it: for a thin inclined disc, (−Y′/q, qX′)·V/m with m = R is exact. For a thick rotator it is an
   empirical field, which is fine given the out-of-sample gate in §7.3.
6. **Keep PA_KIN = 104.3 for the pack axes**, as the plan says. A fitted PA_k ≠ 104.3 is a finding to report, not a reason to re-grid.

## Open decisions for the user

1. **Distance: 5.494 vs 5.43 kpc.** 5.494 is already used consistently across config, `centre.py`, `calibration2d.py` and the Gaia
   perspective term. Only the sBH MGE carries 5.43 (as metadata). Recommendation: keep 5.494 and quote 5.43 (Baumgardt & Vasiliev 2021)
   as a systematic. Switching would mean changing three constants and refitting every pack.
2. **Centre: AvdM10 (`centre.py`).** All kinematic sets use it. The only question is the MGE header's 0.77″-offset centre: confirm what
   the numdens radial profile used.
3. **LVM (the largest data decision).** Options, simplest first:
   - (a) Drop LVM. RVS plus MUSE cover the LOS radial range, except 240–362″, where HST PMs dominate anyway.
   - (b) Keep only the 36 LVM bins at r < 362″, outside RVS, with derived shot noise.
   - (c) Keep everything with derived shot noise and accept the overlap.
   I recommend (b), or (a) if the shot-noise derivation stalls on the meaning of `N`.
4. **LVM shot-noise formula.** Derived from N_eff (luminosity-weighted), or Gemini's 5.4/√N. I recommend derived; see checklist item 3.
5. **`blended == 0` in the DR4 PM sample.** Confirm that it is compatible with the "no blending cut for astrometry" rule (it is an
   astrometric flag, not C*).
6. **Canonical MGE:** `dr4_floor2` (in the grid) vs `mge_direct_refit` (adopted 12-04). They are identical in effect (Δ L < 0.1%).
   Pick one so the manifest can pin it.
7. **Gaia inner cut at 300″.** It is inherited from DR3. DR4 CF reaches 30″, but HST owns the core and the overlap is already
   negligible. Recommendation: keep 300″ for v2 (simplest).
8. **LOS systemic.** Per-dataset fitted v_sys (recommended) vs the current medians.

## Not checked

- What LVM `N` means.
- How many stars `blended == 0` removes (it needs the DR4 source table, which is not on the node).
- MUSE `e_RVel` calibration.
- The veldist 2D prior and run settings for HST (taken from the notebook, not re-verified).
- The sign of the LOS perspective term against an independent source. I used the geometric derivation v_los ≈ v_z + ρ·v_t, and the
  match to LVM `vlos − vlos_corr` (slope +1.000) confirms the sign and size.
- The Gaia s(R) profile itself.
- Whether `numdens` used the AvdM10 centre.
- The RVS per-bin mean-velocity errors: about 1 km/s is a σ/√N estimate, not a measurement.
- Doc 15 (pocomc/GP) and the grid_v3 `config_draft.yaml` beyond its README.
