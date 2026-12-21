# 11 — Option 2: a central HST set that keeps the high-velocity tail ("core_tail"), built and smoke-tested (2026-12-21)

Code: `experiments/fitstat/imbh_diag/core_tail/` = `$W/dr4std/imbh_diag/core_tail/` (md5-identical): `build_core_tail.py`
(design / fit / assemble / inject / smoke), `make_configs.py`, `ct_driver.py`, `read_core_tail.py`, `run_core_tail.sh`,
`tail_selection_check.py`, `explore.py`. Outputs so far: `work_avdm10/design.json` (local copy `design_hybrid.json`),
`design_union.json`, `tail_selection_check.json`. Nothing launched, nothing existing modified, nothing committed.

## 1. Sample

**Rule (default "hybrid"):** inside R_IN = 3" of the centre, every star passing the oMEGACat hq-astrometry flag (Test-3
"quality" mask q, no CMD/membership) OR the Häberle+24 astrometric cuts (qa: nused ≥ 20, baseline ≥ 20 yr, rejected < 15%,
σ_PM < 0.194 mas/yr, χ²x,y < 10; `forecast/prep_stars.py`); outside 3", q only. All 7 fast stars pass qa. The rule
depends on position only, never on velocity.

Why not the two literal alternatives (measured, `tail_selection_check.json`, union sample, core region):
- **q + the 7 fast stars added by hand** selects on velocity. Inside 3" the only qa-not-q stars with v > 60 km/s are A, B,
  E, G, while 86 slow qa-not-q stars would stay out. The tail fraction would be 8/143 = 5.6% instead of 8/225 = 3.6%:
  a 1.6× bias towards the point mass.
- **q ∪ qa over the whole core (`--sample union`, 5,710 stars)** imports a suspect tail. Over 0–17", 24 of the 34 stars with
  v > 60 km/s and 10 of 12 with v > 70 are qa-only. qa-only stars make up 42% of slow stars. Their median max(χ²x, χ²y) is 5.7
  (v > 60) against 3.8 (v < 40) and 2.2 for q. Beyond 3" these are more likely astrometric failures than IMBH-bound stars.

**Why A, B, E, G fail the HQ mask.** B, E and G have `hst_pm_hq_flag` = 0 with χ² = 6.5/4.2, 3.5/5.7 and 5.5/3.8. The q
sample's 99th percentile at R < 5" is 4.4. A has `hst_pm_hq_flag` = 1 and χ² = 1.4/1.8, so it fails a
`selection_hq_astrometry` sub-criterion that is not in our catalogue (unknown). C passes astrometry and fails membership.
**Acceleration does not explain the χ²:** a 3σ_a acceleration (σ_a ≈ 2√15 σ_PM/T, doc 08) adds 0.02–0.07 to the reduced χ²
of a linear fit for these stars. The per-epoch error is ra_err_measured·√nused, and the residual rms is a T²/√720. The largest
physically possible acceleration for A (4.5e4 M☉ at r = R = 0.26") adds ≈ 0.4, and A passes χ² anyway. So the hypothesis
"linear-fit χ² rejects accelerating stars" is **refuted** here. A plausible alternative (not checked) is time-variable
blending of stars that move 2 ACS pixels over the baseline.

## 2. Region, bins, grid

- **Region = the 7 innermost production HST apertures** (0-based 9, 4, 67, 24, 254, 30, 199). They cover 31 pixels of 5",
  775 arcsec², equivalent radius 15.7". Pixel centres run 2.5–19.0" (excluded pixels start at 12.7"). The region holds the
  forecast tail zone (< 3") and the sphere of influence (≈ 13"). Using whole apertures leaves the other 1,399 untouched.
- **Bins:** 0.5" pixels inside the region, grouped into equal-count annuli about AvdM10 (sizes T, 2T, then 4T stars, each
  split into equal-count sectors), T = 150. Hybrid: **3,386 stars (3,298 q + 88 qa-only), 23 bins of 135–154 stars.** Bin 0
  is R < 2.37" (142 stars; A–E). F and G sit in bin 2 (ring 2.37–4.91"). `--centre hb26` shifts only the annulus centre
  (assumed +0.05" E, +0.44" N). The DYNAMITE model stays centred at AvdM10, as are all other sets (doc 01: ≤ 0.15 km/s effect).
- **Grid:** K = 41 cells of 7.20 km/s (the production cell), ±147.6 km/s. The largest component in the hybrid sample is 97.9 km/s (C),
  and 0 stars are off the grid. (Union: 1 star, a qa-only one at 217.6 km/s and 4.7".)
- **Field mixture,** folded exactly into the design matrix (the cell masses sum to 1):
  M'_ik = (1 − ε_b) M_ik + ε_b h² f_field(v_i). It uses the `field_contamination.json` PM Gaussian and the total density
  Σ_f = 0.0070 arcsec⁻²: 5.5 field stars expected over the region, ε_b = 8.4e-4 to 2.4e-3. No extra outlier floor is used: a 1e-3 uniform
  floor has a higher density at 100 km/s than the cluster LOSVD and would absorb A and C. The reader's per-star NLL reports
  1e-5/1e-4/1e-3 floor sensitivities instead.
- veldist: gg_core, multinomial floor, production NUTS settings (300/1000, 0.92, pad_bucket 256, thin 10, seed 5567 + bin).
  **Verified:** K = 41 fits run. A 10/10-iteration fit takes 42 s, mostly compile; 100/100 takes 48 s. A production-length chain
  was > 150 s per bin on the loaded node, so I did not run the real fits (> 10 min total). **The injection test** (`inject`:
  truths Gaussian σ 21, +3% σ 55, +6% σ 45 on bin 0's real errors; posterior P(v > 60/70/90) vs cell-integrated truth) **was only
  code-path tested with 5/10 iterations. It has no science result yet.**

## 3. Main HST set: exact change

`trim_main_hst` (x-East production files) removes apertures 9, 4, 67, 24, 254, 30, 199 (3,014 stars, 31 pixels) and
renumbers the remaining 1,399 bins in their original order. The script asserts that, for every kept aperture,
PM_2dhist, sigma, PM_lap_h0, nstarbin, xbin and ybin are bit-identical and the per-star CSR rows are unchanged.
`hst_veldist_aperture.dat` is unchanged (diff). In x-East, the 3,100 core fine pixels tile exactly the 31 dropped pixels,
and no kept pixel (asserted). Verified on a throwaway pack.

## 4. DYNAMITE

`make_configs.py` copies `decoupled_sbh/config_fin1.yaml` (Test 2: Grid v3 best kinematic model, base row 318). The
changes are: input = new pack, hst_core appended last, qgrid_light_only true, and the sbh file. **CMC** = `mge_sbh_fin1.ecsv`
(CMC-5e3 at mscale 6.52 / rscale 1.45; 1.39e4 M☉ inside 10"). **Cored** = doc-09 Plummer a = 92" scaled ×3.105 to the same
M(< 100") = 1.24e5. That gives 392 M☉ inside 10" and a total of 3.10e5 against 3.05e5. **Bug found:** doc 09's
`mge_plummer_a92_unit1e5.ecsv` has `np.float64(...)` strings in its I/sigma columns and astropy cannot read it.
My copy in core_tail is fixed; the source (and probably the other two doc-09 MGEs) is not.
**Verified:** `ct_driver.py --check` loads the config. hst_core is a ProperMotions set with hist_width 295.2 and hist_bins
[41, 41]; hst_pm has 1,399 apertures. orblib.py:961 bins each PM set on its own hist_width/bins.
**Not verified:** an actual integration with the new set.
Cost: Test 2 needed 41–45 min for 4 models on 38 cores (≈ 7 core-h/model, intrinsic moments on). hst_core adds ~8% histogram
cells. Estimate ≈ 7 core-h/model, 2 × 38 cores, 45–60 min, ≤ 40 GB, ~40–80 GB disk. No M/L reuse.

## 5. Test plan and how to read it

Models: M_BH ∈ {100, 1.5e4, 3e4, 4.5e4} × {CMC, cored} at the Test-2 geometry. Point-vs-extended pairs: cored + 1.5e4 vs
CMC + 100 (equal mass inside 10"), and so on. `read_core_tail.py` reuses the Grid v3 decomposition, which asserts it
reproduces kinchi2. It reports per model: kinchi2 by set/shell, hst_core χ², hst_core per-star exact −2lnL per aperture, and the
tail (observed vs model-expected counts at v > 50/60/70/80, Poisson −2lnL, innermost bin). Forecast (doc 08, R < 3"):
observed 8/4 at v > 60/70 against μ_point 12.3/6.6 and μ_dark 2.4/0.3.

**Caveat that decides how to read it:** the diagonal χ² with the multinomial floor is almost blind to the tail. Every cell has
σ_eff ≥ 1/N ≈ 0.007. A 4% point-vs-dark tail-mass difference spread over ~300 cells gives Δχ² ≈ 0.1. So the NNLS weights
are set by the core σ/shape, and the tail is a **post-hoc prediction scored by the per-star likelihood and the Poisson
counts.** A `statistic: laplace` hst_core would let the tail drive the fit, as a solve-only re-run on the same libraries. That
breaks the Paper-1 "diag χ²" rule, so I did not build it.

## Launch

```
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
printf '%s\n' "bash $W/dr4std/imbh_diag/core_tail/run_core_tail.sh pack"   | ssh -o BatchMode=yes astro-node-1X "$W/launch.sh imbh_coretail_pack"
printf '%s\n' "bash $W/dr4std/imbh_diag/core_tail/run_core_tail.sh models" | ssh -o BatchMode=yes astro-node-1X "$W/launch.sh imbh_coretail_models"
```
(`all` runs both in sequence.) pack: 20 cores (19 fit workers + 1 injection), ≲ 30 GB (inferred), 30–45 min, bound by the
6 injection fits. models: 76 cores, then the reader on 4 workers (~15–30 min). Read: `logs_assemble.log`,
`work_avdm10/inject.json`, `driver_{cmc,cored}.log`, `results.json` and the reader's printed table.
