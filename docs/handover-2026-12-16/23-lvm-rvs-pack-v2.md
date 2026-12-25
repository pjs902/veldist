# 23 — LVM vs Gaia DR4 RVS, Gaia DR4 Tidal-Radius Audit, and Data Pack v2 (2026-12-17)

Scope: Track-3 data decisions and Data Pack v2 preparation for omega Cen Paper 1, building on [16-dataprep-audit.md](file:///Users/pesmith/research/veldist/docs/handover-2026-12-16/16-dataprep-audit.md) and [14-elliptical-addback-plan.md](file:///Users/pesmith/research/veldist/docs/handover-2026-12-16/14-elliptical-addback-plan.md). All Gaia DR4 measurements were computed on `astro-node-13` via [`audit_model012.py`](file:///Users/pesmith/research/veldist/experiments/fitstat/node_workspace/jobs-prep/pack_v2_audit/audit_model012.py) and [`audit_data.py`](file:///Users/pesmith/research/veldist/experiments/fitstat/node_workspace/jobs-prep/pack_v2_audit/audit_data.py); aggregated outputs are committed in [`audit_summary.json`](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/audit_summary.json), [`model012_summary.json`](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/model012_summary.json), and plotted by [`make_audit_figs.py`](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/make_audit_figs.py).

## Verdicts

1. **Drop LVM from Data Pack v2 (RVS + MUSE is strictly better).**
   - **Direct star/flux double counting:** 107/107 LVM bins contain $\ge 3$ Gaia DR4 RVS `keep` stars (`1,625` RVS `keep` stars inside active LVM pixels). Against all Gaia DR4 cluster members ($P > 0.5, G < 20$), RVS `keep` stars alone carry a median **40.2% of the $G_{\rm RP}$-band flux** per LVM bin (IQR 31.7%–48.6%, p90 = 55.7%; 42.3% in the outer 71 bins).
   - **Unfixable-from-first-principles LVM error model:** On best model `012_002`, LVM gives DYNAMITE $\chi^2 = 1{,}756.4$ (all in row 0 = $v$; row 1 = $\sigma$ gives $0.02$; direct $\sum (v-v_{\rm mod})^2/dv^2 = 2{,}321.6$, i.e. $21.7$/bin; residual rms $2.75$ vs median reported $dv = 0.63$ km/s). Deriving luminosity-weighted shot noise from DR4 photometry gives median $N_{\rm eff,RP} = 28.9$ and $\sigma_{\rm shot,RP} = 2.18$ km/s (3.5× larger than reported $dv$), cutting direct $\chi^2$/bin to $1.34$. However, regressing $(v_{\rm LVM}-v_{\rm mod})^2 - dv^2$ on $\sigma_{\rm LOS}^2/N_{\rm eff,RP}$ **fails the doc-16 calibration test**: slope $= 0.37 \pm 0.28$ ($r = 0.13$, not $1.0$) with an unexplained excess floor of $+4.63 \pm 2.24\text{ (km/s)}^2$ ($\approx 2.15$ km/s, likely LVM 35.3″ fiber filling/giant-placement noise). LVM `Nstars` (median 6) is undocumented and barely correlates with $N_{\rm eff,RP}$ ($r = 0.18$). Keeping LVM would require an ad hoc empirical error floor ($\approx 2.65$ km/s), violating the principled-fixes rule.
   - **RVS error model is healthy:** Before blaming RVS for its total $\chi^2 = 1{,}382.3$ (2.95/cell over 18 bins × 26 cells), per-bin inspection on `012_002` shows **median bin $\chi^2 = 30.8$ over 26 cells (1.18/cell)** across 15 healthy bins. **66% of total RVS $\chi^2$ (909.5/1382.3) sits in just 3 bins**: bin 18 ($\chi^2 = 321.3$, uncorrected perspective error $+2.07$ km/s), sparse bin 10 ($N = 18$, $\chi^2 = 294.4$, tail $= 286.1$, perspective error $-1.69$ km/s), and bin 8 ($\chi^2 = 293.8$, $\sigma_{\rm data}=8.60$ vs $\sigma_{\rm mod}=11.34$ km/s).
   - **Zero dispersion constraint and no trustworthy unique region:** LVM contributes zero constraint on $\sigma_{\rm LOS}$ or LOSVD shape (`number_GH: 2`, `dsigma = 100`). Beyond $600''$, RVS-18 already exceeds LVM in mean-$v$ Fisher information ($I_v = 5.76$ vs $4.38$ `eff_RP` / $2.07$ `emp` in $600''\text{–}925''$) and reaches $3\times$ farther. The only LOS gap without LVM is the narrow $240''\text{–}360''$ ring (36 LVM bins, $50.9$ arcmin$^2$), where MUSE already supplies 36 bins ($I_v = 30.5$, 5× LVM's honest $I_v = 4.9\text{–}6.7$), HST + Gaia PM provide full 2D PM coverage (95.5% of LVM pixels lie inside Gaia PM), and LVM's inner 36 bins show the worst residuals (rms $3.62$ km/s).
   - **Keep the RVS $R_{\rm bin} \ge 360''$ inner cut:** Dropping the 6 inner RVS bins is justified by severe RVS crowding/blending rather than MUSE overlap (only 6 RVS–MUSE pairs exist, all heavily blended with $(G - G_{\rm RVS})$ excess $0.83\text{–}1.20$ mag). Inside $360''$, 57%–83% of RVS `keep` stars have $(G - G_{\rm RVS})$ blend excess $> 0.4$ mag (30%–48% $> 0.6$ mag); beyond $600''$ the blended fraction is 0.0%.

2. **Gaia DR4 Membership & Tidal Radius Audit: impose $R_{\rm eq} = 2{,}400''$ ($40'$) and $P > 0.9$ on RVS; Gaia DR4 PM already satisfies both.**
   - **Tidal boundary converges at $R \approx 2{,}200''\text{–}2{,}800''$ ($37'\text{–}47'$):** For $M_{\rm cl} = 3.5\text{–}4.0\times 10^6\,M_\odot$ at $D = 5.494$ kpc, the pericentric Jacobi radius ($r_{\rm peri} \approx 1.5$ kpc, $e \approx 0.65$) is $r_{J,{\rm peri}} = 2{,}165''\text{–}2{,}766''$ ($36.1'\text{–}46.1'$), matching literature King/LIMEPY $r_t = 2{,}816''\text{–}2{,}904''$ ($47'\text{–}48'$).
   - **Direct $5.8\sigma$ detection of tidal wings in DR4 outer isophotes beyond $2{,}500''$:** DR4 star counts ($G < 20$, $P$-weighted) circularise steadily from $b/a = 0.846 \pm 0.005$ ($300''\text{–}450''$) to $b/a = 0.965 \pm 0.005$ ($1{,}200''\text{–}1{,}600''$) and $0.972 \pm 0.010$ ($2{,}000''\text{–}2{,}500''$) at $\text{PA} = 101.5^\circ\text{–}107^\circ$. Beyond $2{,}500''$, isophotes abruptly re-flatten and twist by $+20^\circ$ to $\text{PA} \approx 125^\circ$: $b/a = 0.930 \pm 0.018$ ($2{,}500''\text{–}3{,}100''$, $3.9\sigma$), $0.835 \pm 0.029$ ($3{,}100''\text{–}3{,}800''$, $5.8\sigma$, $\text{PA} = 124.6^\circ \pm 5.5^\circ$), and $0.804 \pm 0.037$ ($3{,}800''\text{–}4{,}800''$, $5.3\sigma$, $\text{PA} = 125.9^\circ \pm 5.3^\circ$).
   - **Surface-density slope break:** $d\ln\Sigma/d\ln R$ steepens to $-5.95$ at $2{,}478''$ and breaks shallower beyond $2{,}800''$ ($-4.73$ at $3{,}253''$, $-2.57$ at $4{,}892''$).
   - **Gaia DR4 PM pack is ALREADY inside $R_{\rm eq} = 2{,}400''$:** Despite doc 17's bounding-box number ($3{,}373''$), active pixels in `gaia_veldist_pm_2dhist.npz` (69 bins, 30,035 stars, $P > 0.9$) end at **$R_{\rm pix,max} = 2{,}406''$ ($40.1'$)** (outermost bin centroid $1{,}995''$), with expected field contamination $< 0.9\%$ everywhere inside $25'$ and $1.4\%$ at $35'\text{–}42'$ (vs $8.7\%$ at $50'\text{–}60'$ and $23.8\%$ at $60'\text{–}75'$). Note that outer tangential anisotropy ($\sigma_T/\sigma_R = 1.08\text{–}1.15$ over $20'\text{–}35'$, jumping to $1.41$ beyond $60'$) is already present inside $2{,}400''$; $R_{\rm eq} = 1{,}800''$ ($30'$) is noted as an optional stricter sensitivity cut.
   - **Gaia DR4 RVS currently crosses the tidal boundary:** Active RVS-18 pixels reach $R_{\rm pix,max} = 3{,}333''$ ($55.6'$), with 5 outer bins reaching $2{,}647''\text{–}3{,}333''$. Truncating RVS stars and pixels at **$R \le 2{,}400''$ ($40'$)** and raising membership to **$P > 0.9$** aligns RVS with Gaia PM, removes stars in the $2{,}500''+$ tidal-wing zone (where $\sigma_{\rm LOS}$ flattens and contamination rises to $3.3\%$), and costs only $\sim 13\text{–}17$ stars out of $1{,}554$.
   - **Canonical MGE (`mge_dr4_floor2.ecsv`) is safe to pin:** Only **0.27%** of MGE light lies outside $2{,}400''$ ($0.48\%$ in the outermost $\sigma = 1{,}773''$ Gaussian), so tidal wings beyond $2{,}500''$ have negligible impact on the gravitational potential inside $R_{\rm eq}$ while preserving a smooth outer potential for DYNAMITE's `logrmax = 3.7` ($5{,}012''$) grid.

3. **LOS Perspective Rotation, Systemic Velocity Fit, and MUSE `e_RVel`:**
   - Implemented shared, unit-tested [`los_frame.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/los_frame.py) + [`test_los_frame.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/test_los_frame.py) (4/4 tests passing). Reproduces LVM `vlos - vlos_corr` with slope $0.9999$, rms $0.0047$ km/s (MUSE: slope $0.9980$, rms $0.0034$ km/s).
   - Perspective-correcting RVS snaps its kinematic PA from $109.1^\circ \pm 5.1^\circ$ (plane gradient $115.8^\circ$) directly onto $103.3^\circ \pm 5.0^\circ$ (plane gradient $104.7^\circ$, matching $\text{PA}_{\rm kin} = 104.3^\circ$).
   - Per-dataset systemic velocity uses a joint monopole ($m=0$) + 6-ring azimuthal dipole ($m=1$) GLS fit (`fit_systemic_velocity`), separating $v_{\rm sys}$ from rotation without coverage bias and absorbing the real $\approx 1.2$ km/s MUSE-vs-APOGEE/RVS instrumental zero-point offset (MUSE $v_{\rm sys} = 232.80 \pm 0.09$ vs raw median $232.60$ km/s; RVS $v_{\rm sys} = 234.09 \pm 0.23$ km/s).
   - **MUSE `e_RVel` calibration check vs APOGEE** (7 HQ matches $< 0.5''$): `v_MUSE - v_APOGEE = -2.07 +/- 0.94` km/s, **`rmad_z = 1.25`**, `std_z = 1.13` (consistent with 1.0 for $N = 7$; no gross error-scale bias in HQ MUSE velocities).

4. **Data Pack v2 Built & Verified (`$W/dr4std/pack_v2/`, `CHECK_PACK_V2 PASS`):**
   - Reproducible LOS refit scripts: [`build_muse_los_pack.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/build_muse_los_pack.py), [`build_rvs_los_pack.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/build_rvs_los_pack.py).
   - LOSVD row normalisation added directly to `veldist.write_dynamite_kinematics(..., normalize_rows=True)` ([`veldist.py`](file:///Users/pesmith/research/veldist/src/veldist/veldist.py#L1512-L1760), unit-tested in [`test_dynamite_export_1d.py`](file:///Users/pesmith/research/veldist/tests/test_dynamite_export_1d.py)).
   - Canonical MGE installed with corrected header and centre label: [`mge_dr4_floor2.ecsv`](file:///Users/pesmith/research/omegaCen-wt-pack/numdens/mge/products/mge_dr4_floor2.ecsv) (confirmed `numdens` scripts `legacy.py:15` and `dr4_gaia_inputs.py:23` used `201.6970988, -47.4794533`, $0.77''$ from AvdM10; impact nil for $\sigma \ge 2''$).
   - Fixed `LVM/combined_map/map.ipynb` cell 10 `PSF = 0.0` (so any future regeneration stays compliant with A6).
   - Manifest-tracked builder & strict checker with one-argument `--hst-dir` swap: [`build_pack_v2.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/build_pack_v2.py), [`check_pack_v2.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/check_pack_v2.py) (5/5 unit tests passing in [`test_pack_v2.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/test_pack_v2.py)).
   - Built on `astro-node-13` (`t3_packv2_build2_n13`, exit 0, `MANIFEST.ecsv` mirrored at [`experiments/fitstat/pack_v2/MANIFEST.ecsv`](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/MANIFEST.ecsv)): 14 config-read files + `MANIFEST.ecsv`, LVM dropped, RVS (17 bins, 1,525 stars; $R_{\rm bin} \ge 360''$, $R \le 2{,}400''$, $P \ge 0.9$, $N \ge 25$) and MUSE (166 bins, 24,925 stars) both verified at `PSF = 0`, `perspective_corrected = True`, row sums `[1.000000, 1.000000]`, zeroed mean $v$, and x-East kinematic dipole within $1.6^\circ\text{–}1.7^\circ$ of $\text{PA}_{\rm kin} = 104.3^\circ$.
   - **Gate 7.8 Re-solve & Diff (`012_002`, seed `4242`) PASSED:** Complete Data Pack v2 (with elliptical Gaia-DR4 HST swapped in via `--hst-dir $W/dr4std/pack_v2/hst`) improved **every single surviving component** vs Grid v1 production (`kinchi2: 553,257.75 -> 539,327.16`, **$\Delta\text{kinchi2} = -13,930.59$**; `chi2: 585,848.34 -> 571,157.99`, **$\Delta\chi^2 = -14,690.34$**): `hst_pm` $-11,320.94$, `gaia_pm` $-402.54$, `rvs` $-371.91$, `veldist` (MUSE) $-186.16$, `intrinsic` $-521.73$, plus LVM dropped ($-1,887.06$). Results saved in [`resolve_diff_012_los_only.json`](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/resolve_diff_012_los_only.json) and [`resolve_diff_012_full.json`](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/resolve_diff_012_full.json).

---

## 1. LVM vs Gaia DR4 RVS Comparison

Figures: [fig1_lvm_vs_rvs_coverage_overlap.png](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/figs/fig1_lvm_vs_rvs_coverage_overlap.png), [fig2_lvm_vs_rvs_health_consistency.png](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/figs/fig2_lvm_vs_rvs_health_consistency.png).

### 1.1 Spatial and Radial Coverage

| Dataset | Bins | Active pix | Pixel size | Area [arcmin$^2$] | $R_{\rm pix}$ min / p50 / p90 / max [$''$] |
|---|---:|---:|---|---:|---|
| MUSE (`veldist`) | 166 | 1,192 | $15''\times 15''$ | 74.5 | 11 / 206 / 282 / 335 |
| HST PM | 1,406 | 11,319 | $5''\times 5''$ | 78.6 | 4 / 213 / 291 / 347 |
| LVM | 107 | 1,939 | $32''\times 32''$ | 551.5 | 240 / 625 / 803 / 916 |
| RVS-18 (pack) | 18 | 744 | $60''\times 60''$ | 744.0 | 362 / 847 / 1,510 / 3,333 |
| RVS-24 (`all24`) | 24 | 892 | $60''\times 60''$ | 892.0 | 42 / 755 / 1,422 / 3,333 |
| Gaia DR4 PM | 69 | 9,181 | $30''\times 30''$ | 2,295.3 | 289 / 1,197 / 1,842 / 2,406 |

- **Pixel overlaps with LVM (1,939 active pixels, 551.5 arcmin$^2$):** 1,279 pixels (66.0%) lie inside active RVS-18 pixels, 1,577 (81.3%) inside RVS-24, 35 inside MUSE, 41 inside HST, and **1,851 (95.5%) inside Gaia DR4 PM**.
- **Inner 36 LVM bins ($r_{\rm cen} < 362''$, $262''\text{–}357''$, 50.9 arcmin$^2$):** 100% of their pixels lie inside RVS-24 (`mean_frac_in_rvs24 = 1.000`), 19 bins touch MUSE (`18.2%` of pixels), 21 touch HST (`19.4%` of pixels), and nearly all sit inside Gaia DR4 PM.
- **Why the 6 inner RVS bins ($R < 360''$) must stay dropped:** Only 6 positional pairs ($< 0.5''$) exist between RVS `keep` and MUSE HQ (`28,438` stars), and all 6 have severe $(G - G_{\rm RVS})$ spectral blending excess ($0.83\text{–}1.20$ mag) with wild velocity differences ($-46$ to $+45$ km/s). Across the whole RVS `keep` sample:
  - $R < 180''$ ($N = 162$): **82.7%** have blend excess $> 0.4$ mag (**48.1%** $> 0.6$ mag).
  - $180''\text{–}360''$ ($N = 539$): **57.1%** $> 0.4$ mag (**30.4%** $> 0.6$ mag).
  - $360''\text{–}600''$ ($N = 899$): **25.5%** $> 0.4$ mag (**11.7%** $> 0.6$ mag; median $+0.17$ mag).
  - $R > 600''$ ($N = 840$): **0.0%–0.4%** $> 0.4$ mag (median $-0.07$ to $-0.12$ mag).
  Previous `inv/rvs_blend/comparison_table.csv` confirms this inflates $\sigma_{\rm LOS}$ by up to $2.8$ km/s in the inner 6 bins (e.g. bin 13: $16.55 \to 13.72$ km/s under `blend04`), whereas bins at $R \ge 360''$ change by $< 0.3$ km/s (except one bin at $566''$). Keeping $R_{\rm bin} \ge 360''$ is therefore physically required by crowding, not merely overlap avoidance.

### 1.2 Star Overlap, RVS Flux Share, and LVM Shot Noise

Projecting Gaia DR4 wide members ($P > 0.5$, $G < 20$) and RVS `keep` stars ($G_{\rm RVS} \le 14$) onto the exact LVM pixel grid (`lvm_aperture.dat` + `lvm_bins.dat`):

- **Star overlap:** `1,625` RVS `keep` stars (`2,148` all-RVS stars) fall inside active LVM pixels; **107/107** LVM bins have $\ge 3$ RVS `keep` stars (102/107 have $\ge 5$).
- **RVS flux share per LVM bin:**
  - $G_{\rm RP}$-band (630–1050 nm, matching red-optical giant light): median **40.2%**, IQR **31.7%–48.6%**, p10–p90 **25.7%–55.7%** (outer 71 bins median **42.3%**, inner 36 bins **35.8%**).
  - $G$-band: median **39.5%** (IQR 32.7%–48.0%, p90 55.3%).
  - $G_{\rm BP}$-band: median **30.8%** (IQR 23.8%–38.7%).
- **Luminosity-weighted $N_{\rm eff} = (\sum L_i)^2 / \sum L_i^2$ and shot noise $\sigma_{\rm shot} = \sigma_{\rm LOS}(r)/\sqrt{N_{\rm eff}}$:**
  - $N_{\rm eff,RP}$: median **28.9** (IQR 15.9–40.7, p10–p90 12.0–57.8); $N_{\rm eff,G}$: median **32.3**.
  - $\sigma_{\rm shot,RP}$: median **2.18 km/s** (IQR 1.78–2.87, p10–p90 1.58–3.59 km/s), against median reported LVM `dv = 0.63 km/s` (IQR 0.56–0.73).
  - Effective error $dv_{\rm eff,RP} = \sqrt{dv^2 + \sigma_{\rm shot,RP}^2}$: median **2.34 km/s** (IQR 1.97–2.96 km/s).
  - Unresolved stars fainter than $G = 20$ contribute $\lesssim 10\text{–}15\%$ to $\sum L_i$ and negligibly to $\sum L_i^2$, which would reduce $\sigma_{\rm shot}$ by only $\sim 10\%$, leaving the conclusion unchanged.
- **LVM `Nstars` meaning:** Median `Nstars = 6` vs median $N_{\rm RVS} = 12$ and $N_{\rm eff,RP} = 28.9$. Correlation with $N_{\rm eff,RP}$ is only $r = 0.18$ (with $N_{\rm RVS}$: $r = 0.50$). It is not the stellar $N_{\rm eff}$.

### 1.3 Mean-Velocity Fisher Information and LOSVD Shape

Total Fisher information on mean LOS velocity $I_v = \sum 1/\sigma_{\bar v}^2$ [(km/s)$^{-2}$] per radial annulus:

| Annulus | Area [arcmin$^2$] | MUSE $I_v$ ($n$) | RVS-18 $I_v$ ($n$) | RVS star $I_v$ ($N_*$) | LVM raw $dv$ (invalid) | LVM $dv_{\rm eff,RP}$ | LVM emp. floor ($2.65$ km/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| $0''\text{–}240''$ | 50.3 | **76.2** (130) | 0.00 (0) | 0.84 (162) | 0.0 (0) | 0.00 | 0.00 |
| $240''\text{–}360''$ | 62.8 | **30.5** (36) | 0.00 (0) | 1.75 (539) | 112.8 (36) | 6.74 | 4.86 |
| $360''\text{–}600''$ | 201.1 | 0.0 (0) | 3.41 (4) | 5.43 (899) | 140.8 (54) | 9.80 | 7.24 |
| $600''\text{–}925''$ | 432.5 | 0.0 (0) | **5.76** (7) | 3.93 (485) | 16.0 (17) | 4.38 | 2.07 |
| $925''\text{–}1800''$ | 2,080.8 | 0.0 (0) | **0.35** (1) | 4.12 (321) | 0.0 (0) | 0.00 | 0.00 |
| $1800''\text{–}2700''$ | 3,534.3 | 0.0 (0) | **5.86** (6) | 0.37 (30) | 0.0 (0) | 0.00 | 0.00 |

- Once shot noise is included, LVM's naive $I_v$ drops by **16×–23×**.
- RVS measures the full 26-cell LOSVD ($\bar v$, $\sigma_{\rm LOS}$, kurtosis/skewness); LVM has `number_GH: 2` and `dsigma = 100`, providing **zero** constraint on $\sigma_{\rm LOS}$ or LOSVD shape (model `012_002` row 1 $\chi^2 = 0.021$).
- In $360''\text{–}600''$, LVM's apparent $I_v = 7.2\text{–}9.8$ vs RVS's $3.4\text{–}5.4$ is neither independent (40% shared flux) nor backed by a valid error model (below). Beyond $600''$, RVS dominates even in raw mean-$v$ information.

### 1.4 Overlap Consistency After LOS Perspective Correction

- Applying `los_frame.los_perspective_term` to RVS removes the PA $\approx 206^\circ$ perspective dipole ($-1.69$ to $+2.07$ km/s per bin):
  - RVS `360–925"` uncorrected: $V_{\rm rot} = 5.20 \pm 0.43$ km/s, $\text{PA}_{\rm kin} = 109.1^\circ \pm 5.1^\circ$ (plane grad PA $112.5^\circ$; all-RVS plane grad PA $115.8^\circ$).
  - RVS `360–925"` **perspective-corrected**: $V_{\rm rot} = 5.29 \pm 0.43$ km/s, **$\text{PA}_{\rm kin} = 103.3^\circ \pm 5.0^\circ$** (all-RVS plane grad PA **$104.7^\circ$**).
  - LVM outer 71 bins (`eff_RP`): $V_{\rm rot} = 6.57 \pm 0.35$ km/s, $\text{PA}_{\rm kin} = 101.1^\circ \pm 3.6^\circ$ (weighted toward $360''\text{–}600''$ where RVS gives $V_{\rm rot} = 6.00 \pm 0.69$ km/s at $\text{PA} = 99.4^\circ \pm 6.9^\circ$).
  - LVM inner 36 bins (`eff_RP`): $V_{\rm rot} = 7.96 \pm 0.53$ km/s, $\text{PA}_{\rm kin} = 95.7^\circ \pm 4.1^\circ$ (anomalously high and noisy relative to MUSE $5.63 \pm 0.13$ km/s at $102.4^\circ \pm 1.4^\circ$).
- Bin-by-bin across all 107 overlapping LVM bins ($\ge 3$ RVS stars each): correlation $r = 0.712$, mean difference $\langle v_{\rm LVM} - v_{\rm RVS}\rangle = -0.32$ km/s, rms difference $4.48$ km/s, reduced $\chi^2/\text{bin} = 0.88$ under $dv_{\rm eff,RP}$ (vs $1.28$ under raw $dv$).

### 1.5 Error-Model Health on Best Model `012_002`

- **LVM:** DYNAMITE $\chi^2 = 1{,}756.4$ (row 0 = $1{,}756.40$, row 1 = $0.021$); direct $\sum (v-v_{\rm mod})^2/dv^2 = 2{,}321.6$ ($21.7$/bin); residual rms $2.75$ km/s overall (**$3.62$ km/s in the inner 36 bins**, $2.18$ km/s in the outer 71 bins).
  - Under $dv_{\rm eff,RP}$: direct $\chi^2 = 143.1$ ($1.34$/bin).
  - **Doc-16 regression test:** regressing $(v_{\rm LVM} - v_{\rm mod})^2 - dv^2$ on $\sigma_{\rm LOS}^2/N_{\rm eff,RP}$ yields **intercept $= +4.63 \pm 2.24\text{ (km/s)}^2$, slope $= 0.37 \pm 0.28$, $r = 0.127$** (in $G$-band: intercept $+4.24 \pm 2.17$, slope $0.47 \pm 0.30$, $r = 0.154$). Regressing on $\sigma_{\rm LOS}^2/N_{\rm stars}$ yields intercept $+1.99 \pm 1.67$, slope $0.138 \pm 0.032$, $r = 0.390$. Neither matches the theoretical slope $= 1$, intercept $= 0$, confirming an unmodelled fiber-sampling / bright-star placement scatter floor ($\sim 2.15\text{–}2.65$ km/s).
- **RVS:** Total $\chi^2 = 1{,}382.3$ over 18 bins × 26 cells (2.95/cell; core cells $355.0 / 140 = 2.54$/cell, tail cells $1{,}027.4 / 328 = 3.13$/cell; `dlosvd` floor cells contribute only $0.14$).
  - **Median bin $\chi^2 = 30.8$ (1.18/cell)**; quantiles `[4.3, 14.7, 30.8, 60.3, 294.0, 321.3]`.
  - **Just 3 bins generate 909.5/1,382.3 (66%) of RVS $\chi^2$:**
    1. Bin 18 ($R = 2{,}372''$, $N = 76$): $\chi^2 = 321.3$ (`core = 71.9`, `tail = 249.3`), uncorrected perspective shift $\Delta v_p = +2.07$ km/s (`v_d = +2.67` vs `v_m = -1.34`), $\sigma_d = 7.45$ vs $\sigma_m = 9.05$.
    2. Bin 10 ($R = 1{,}824''$, **$N = 18$**): $\chi^2 = 294.4$ (`core = 8.3`, `tail = 286.1`), $\Delta v_p = -1.69$ km/s, $\sigma_d = 5.66$ vs $\sigma_m = 8.96$.
    3. Bin 8 ($R = 722''$, $N = 114$): $\chi^2 = 293.8$ (`core = 25.7`, `tail = 268.0`), $\Delta v_p = -0.67$ km/s, $\sigma_d = 8.60$ vs $\sigma_m = 11.34$.
  - Across all 18 bins, $\mathrm{corr}(v_{\rm data} - v_{\rm mod}, \Delta v_p) = +0.374$. The remaining 15 bins are well-behaved; the tail excess in bins 8/10/18 reflects the narrower observed dispersion than constant-$M/L$ model `012_002` plus the uncorrected perspective shifts and tiny $N = 18$ bin 10.

---

## 2. Gaia DR4 Membership & Tidal Radius Audit

Figures: [fig3_tidal_kinematics_membership.png](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/figs/fig3_tidal_kinematics_membership.png), [fig4_tidal_density_mge_isophotes.png](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/figs/fig4_tidal_density_mge_isophotes.png).

### 2.1 Jacobi / Tidal Radius of omega Cen

At $D = 5.494$ kpc ($1'' = 0.02664$ pc, $1' = 1.598$ pc):

| Regime | $M = 3.5\times 10^6\,M_\odot$ | $M = 3.8\times 10^6\,M_\odot$ | $M = 4.0\times 10^6\,M_\odot$ |
|---|---|---|---|
| Pericentre $r_{\rm peri}=1.5$ kpc, eccentric $(3+e)\Omega_p^2$ | $57.7$ pc ($2{,}165'' / 36.1'$) | $59.3$ pc ($2{,}225'' / 37.1'$) | $60.3$ pc ($2{,}263'' / 37.7'$) |
| Pericentre $r_{\rm peri}=1.5$ kpc, flat RC $2\Omega_p^2$ | $70.5$ pc ($2{,}646'' / 44.1'$) | $72.4$ pc ($2{,}719'' / 45.3'$) | $73.7$ pc ($2{,}766'' / 46.1'$) |
| Present $R_{\rm GC}=6.4$ kpc, $V_c=235$ km/s, $2\Omega^2$ | $177.4$ pc ($6{,}660'' / 111'$) | $182.3$ pc ($6{,}845'' / 114'$) | $185.5$ pc ($6{,}963'' / 116'$) |

Literature truncation radii match the pericentric Jacobi window: Baumgardt & Hilker (2018) $r_t \approx 75\text{ pc} \approx 2{,}816''$ ($46.9'$), de Boer et al. (2019) LIMEPY $r_t \approx 2{,}820''$ ($47.0'$), Harris (2010) King $r_t = 2{,}904''$ ($48.4'$).

### 2.2 Membership Selection & Kinematics Out to $R_{\max}$

- **Gaia DR4 PM (`veldist_input_dr4.parquet`, 34,038 stars; pack `gaia_veldist_pm_2dhist.npz`, 69 bins, 30,035 stars):**
  - Selection: membership v3 $P > 0.9$, `unreliable_astrometry != 1`, `ruwe < 1.4`, `ipd_frac_multi_peak <= 10`, `blended == 0`, `visibility_periods_used >= 10`, $s \cdot e < 0.5\sigma$, $r \ge 300''$.
  - **Actual active pack extent:** $R_{\rm pix} = 289''\text{–}2{,}406''$ ($4.8'\text{–}40.1'$); outermost bin centroid $1{,}995''$ ($33.2'$). (Doc 17's $3{,}373''$ was the empty grid corner.)
  - **DR4 Crowded-Field (CF) vs AGIS contamination check (cross-track alert):** Direct check of `veldist_input_dr4.csv` shows the `in300` ($R \ge 300''$) cut removes 2,787 of 2,803 CF stars. Inside $R \ge 300''$, only **16 of 30,462 stars (0.053%)** are `crowded_field_source` (`12/552` at $300''\text{–}360''$, `2/1,080` at $360''\text{–}450''$, `2/3,347` at $450''\text{–}600''$, and **0 of 25,483 beyond $600''$**). Thus `gaia_veldist_pm_2dhist.npz` is **99.95% pure AGIS** and immune to the DR4 CF Dec/rotation systematic ($< 0.002$ mas/yr $= < 0.05$ km/s even in $300''\text{–}360''$).
  - **Contamination vs $R$:** Expected $\langle 1 - P \rangle$ is $0.02\%\text{–}0.09\%$ inside $25'$ ($1{,}500''$). Extending to the wide DR4 member catalogue out to $75'$, the fraction of quality-cut stars with $0.5 < P < 0.9$ rises from $0.1\%$ ($<24'$) to $0.7\%$ ($29'\text{–}35'$), $1.4\%$ ($35'\text{–}42'$), $3.6\%$ ($42'\text{–}50'$), $8.7\%$ ($50'\text{–}60'$), and **$23.8\%$ ($60'\text{–}75'$)**.
  - **Radial & azimuthal PM kinematics:**
    - $\langle v_R \rangle$ is consistent with zero ($\pm 0.1$ km/s) out to $29'$ ($1{,}740''$), then drifts mildly negative: $-0.39 \pm 0.19$ km/s ($29'\text{–}35'$), $-0.33 \pm 0.26$ km/s ($35'\text{–}42'$), $-0.66 \pm 0.34$ km/s ($42'\text{–}50'$).
    - Azimuthal $m=1, 2$ flow harmonics are quiet over $18'\text{–}27'$ ($\le 0.24 \pm 0.10$ km/s) and $27'\text{–}36'$ ($m=1$ in $v_R$: $0.53 \pm 0.24$ km/s at PA $225^\circ$, within DR4's $0.26\text{–}0.78$ km/s spatially correlated PM systematic).
    - **Anisotropy $\sigma_T/\sigma_R$:** Radially biased at $3'\text{–}13'$ ($0.83\text{–}0.88$), isotropic at $16'\text{–}20'$ ($1.021$), tangentially biased at $20'\text{–}35'$ ($1.081 \to 1.095 \to 1.153$), and spikes to **$1.405$** at $60'\text{–}75'$ ($\sigma_R = 2.93 \pm 0.28$, $\sigma_T = 4.11 \pm 0.36$ km/s). Tangential anisotropy over $20'\text{–}35'$ is consistent with preferential tidal stripping of radial orbits near $0.5\text{–}0.8\,r_{J,{\rm peri}}$.
- **Gaia DR4 RVS (`veldist_input_rvs.parquet`, 2,440 `keep` stars; pack RVS-18, 1,554 stars):**
  - Selection: `all_source_rvs`, $G_{\rm RVS} \le 14$, epoch variability $p \ge 10^{-4}$, per-annulus $4\sigma$ clip, $P > 0.5$.
  - **Purity:** Because RVS stars are bright giants, **99.9% already have $P > 0.9$** (only 1 star of 1,554 in RVS-18 has $0.5 < P < 0.9$; total expected contamination $< 0.9$ stars). Raising the cut to $P > 0.9$ matches Gaia PM at negligible cost.
  - **Extent & tidal zone:** Active RVS-18 pixels reach **$3{,}333''$ ($55.6'$)**; 5 bins (bins 13, 14, 16, 17, 18) extend to $2{,}647''\text{–}3{,}333''$. Beyond $30'$ ($1{,}800''$), only 34 RVS `keep` stars exist ($18$ in $30'\text{–}38'$, $14$ in $38'\text{–}48'$, $2$ in $48'\text{–}72'$); $\sigma_{\rm LOS}$ flattens at $6.96 \pm 1.30$ and $6.53 \pm 1.45$ km/s (vs PM $\sigma_R = 5.25 \to 4.79$ km/s) and contamination rises from $0.1\%$ to $3.3\%$.

### 2.3 DR4 Surface Density, MGE Outer Gaussians, and Outer Isophotes

| Ring [$''$] | $\sum P$ | $d\ln\Sigma/d\ln R$ | $b/a$ (DR4 $m=2$) | Major-axis PA [$^\circ$] | $A_2$ SNR |
|---|---:|---:|---:|---:|---:|
| $300\text{–}450$ | 76,485 | $-2.29$ | $0.846 \pm 0.005$ | $101.5 \pm 0.8$ | 32.7 |
| $450\text{–}650$ | 55,351 | $-2.86$ | $0.841 \pm 0.004$ | $103.2 \pm 0.6$ | 38.5 |
| $650\text{–}900$ | 35,884 | $-3.02$ | $0.852 \pm 0.005$ | $101.4 \pm 0.9$ | 27.9 |
| $900\text{–}1{,}200$ | 21,510 | $-3.63$ | $0.898 \pm 0.005$ | $104.0 \pm 1.4$ | 19.7 |
| $1{,}200\text{–}1{,}600$ | 11,744 | $-4.91$ | $0.965 \pm 0.005$ | $107.0 \pm 4.2$ | 6.6 |
| $1{,}600\text{–}2{,}000$ | 3,905 | $-5.37$ | $0.959 \pm 0.008$ | $121.4 \pm 6.3$ | 5.0 |
| $2{,}000\text{–}2{,}500$ | 1,791 | $-5.70$ | $0.972 \pm 0.010$ | $146.2 \pm 13.3$ | 2.7 |
| **$2{,}500\text{–}3{,}100$** | 729 | $-5.72$ | **$0.930 \pm 0.018$** | **$121.7 \pm 7.8$** | **3.9** |
| **$3{,}100\text{–}3{,}800$** | 344 | $-4.85$ | **$0.835 \pm 0.029$** | **$124.6 \pm 5.5$** | **5.8** |
| **$3{,}800\text{–}4{,}800$** | 190 | $-5.25$ | **$0.804 \pm 0.037$** | **$125.9 \pm 5.3$** | **5.3** |

- **Tidal-wing detection:** The cluster isophotes circularise cleanly to $b/a \approx 0.97$ at $2{,}000''\text{–}2{,}500''$, then abruptly re-flatten to $b/a = 0.835 \pm 0.029$ ($5.8\sigma$) and $0.804 \pm 0.037$ ($5.3\sigma$) at $\text{PA} \approx 125^\circ$ beyond $2{,}500''$, accompanied by a break in $d\ln\Sigma/d\ln R$ from $-5.95$ ($2{,}478''$) to $-4.73$ ($3{,}253''$) and $-2.57$ ($4{,}892''$).
- **Equilibrium region recommendation:** Adopt **$R_{\rm eq} = 2{,}400''$ ($40'$)** as the outer data boundary for Pack v2:
  - Strictly inside the $2{,}500''$ tidal-wing onset and $r_{J,{\rm peri}}$ ($2{,}165''\text{–}2{,}766''$);
  - Matches the existing Gaia DR4 PM pack ($R_{\rm pix,max} = 2{,}406''$, zero rebuild required for PM);
  - Clips only the 5 outer RVS bins' pixels and $\sim 13\text{–}17$ stars beyond $2{,}400''$ (while enforcing $P > 0.9$ on RVS);
  - Leaves `mge_dr4_floor2.ecsv` safe as canonical ($L(>2{,}400'') = 0.27\%$, $\sigma = 1{,}773''$ Gaussian carries only $0.48\%$ of total light).
  - Flag $R_{\rm eq} = 1{,}800''$ ($30'$) as an explicit sensitivity option if we also wish to test exclusion of the $30'\text{–}40'$ tangential-anisotropy / mild-$\langle v_R\rangle$ transition zone.

---

## 3. LOS Perspective Correction, Systemic Velocity, and MUSE `e_RVel`

- **Shared module:** [`dynamite_dataprep/los_frame.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/los_frame.py) pins `RA0 = 201.696833`, `DEC0 = -47.479569`, `D_KPC = 5.494`, `MU_RA_BULK = -3.2490` mas/yr, `MU_DEC_BULK = -6.7217` mas/yr, and implements `los_perspective_term`, `los_perspective_from_west`, `los_perspective_from_radec`, `pm_perspective_expected`, and `fit_systemic_velocity`.
- **Unit tests (`test_los_frame.py`, 4/4 passed):**
  1. Reproduces `vlos - vlos_corr` in `LVM/combined_map/rotation_map_combined.fits` (LVM: slope $0.9999$, rms $0.0047$ km/s; MUSE: slope $0.9980$, rms $0.0034$ km/s).
  2. Verifies x-East vs x-West sign equivalence and physical sign (SW positive, NE negative).
  3. Verifies exact 3D projection consistency between PM and LOS perspective terms.
  4. Verifies `fit_systemic_velocity` recovers unbiased $v_{\rm sys}$ on an asymmetrically sampled rotating mock where the sample median is biased by $> 1.0$ km/s.
- **Reproducible refit scripts:**
  - MUSE: [`build_muse_los_pack.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/build_muse_los_pack.py) (166 bins, 21-bin grid, `normalize_rows=True`, `PSF=0`, `perspective_corrected=True`, `v_sys` via 6-ring monopole+dipole fit).
  - RVS: [`build_rvs_los_pack.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/build_rvs_los_pack.py) (configurable `--p-min 0.9`, `--rmin-bin-center 360`, `--rmax-arcsec 2400`, `normalize_rows=True`, `PSF=0`, `perspective_corrected=True`, `v_sys` via 6-ring monopole+dipole fit).
  - `veldist` writer updated with `normalize_rows=True` ([`veldist.py`](file:///Users/pesmith/research/veldist/src/veldist/veldist.py#L1512-L1760), tested in [`test_dynamite_export_1d.py`](file:///Users/pesmith/research/veldist/tests/test_dynamite_export_1d.py), 4/4 passed).
- **MUSE `e_RVel` calibration vs APOGEE:** 7 HQ matches ($< 0.5''$, APOGEE `VSCATTER < 1 km/s`) give `v_MUSE - v_APOGEE = -2.07 +/- 0.94` km/s, `rmad_dv = 1.98` km/s, `med_e_muse = 1.75` km/s, `rmad_z = 1.25`, `std_z = 1.13`. Consistent with 1.0 within small-$N$ uncertainty; no inflation applied to HQ MUSE errors.

---

## 4. Data Pack v2 Build & Verification (`$W/dr4std/pack_v2/`)

- **Canonical MGE:** [`numdens/mge/products/mge_dr4_floor2.ecsv`](file:///Users/pesmith/research/omegaCen-wt-pack/numdens/mge/products/mge_dr4_floor2.ecsv) — numerical rows bit-identical to the grid's `mge_dr4_floor2.ecsv` ($L(<R)$ matches `mge_direct_refit.ecsv` within $0.1\%$ everywhere: $0.99933$ at $2''$, $1.00111$ at $5''$, $1.00000$ beyond $50''$), with truthful DR4 provenance header and explicit centre note (`numdens` used `201.6970988, -47.4794533`, $0.77''$ from AvdM10).
- **LVM source fix:** `LVM/combined_map/map.ipynb` cell 10 updated from `PSF = 1.0` to `PSF = 0.0`, with `perspective_corrected = True` and `gh_order_note` documented.
- **Pack v2 builder & checker:** [`build_pack_v2.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/build_pack_v2.py) and [`check_pack_v2.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/check_pack_v2.py) (5/5 unit tests passing in [`test_pack_v2.py`](file:///Users/pesmith/research/omegaCen-wt-pack/dynamite_dataprep/test_pack_v2.py)). Swapping in the elliptical DR4 HST pack is one CLI flag (`--hst-dir $W/dr4std/pack_v2/hst`). Writes only the 14 config-read files plus [`MANIFEST.ecsv`](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/MANIFEST.ecsv) and preserves sibling subdirectories (`$W/dr4std/pack_v2/hst/` untouched).
- **Completed build (`t3_packv2_build2_n13`, `astro-node-13`, exit 0, 32.5 min total):**

| Kinematic Set | Bins | Stars | $v_{\rm sys}$ [km/s] | $\langle v_{\rm bin}\rangle$ [km/s] | x-East $\theta_{\rm maj}$ (vs PA $104.3^\circ$) | Row sums | `PSF` / `persp` |
|---|---:|---:|---:|---:|---:|---:|---|
| `veldist` (MUSE) | 166 | 24,925 (`max_dN_vs_ref=0`) | $232.792 \pm 0.106$ (med $232.597$) | $-0.037$ | $347.4^\circ$ ($1.7^\circ$, mirror $0.00$) | $[1.000000, 1.000000]$ | `0.0` / `True` |
| `rvs` (Gaia DR4 RVS) | 17 | 1,525 ($R_{\rm bin}\ge 360''$, $R\le 2{,}400''$, $P\ge 0.9$, $N\ge 25$) | $234.137 \pm 0.229$ (med $233.935$) | $-0.015$ | $344.1^\circ$ ($1.6^\circ$, mirror $0.00$) | $[1.000000, 1.000000]$ | `0.0` / `True` |
| `hst_pm` (HST PM) | 1,406 | 610,821 (elliptical Gaia-DR4 add-back, MD5 `7c0ccef9...`) | — | — | `angle_deg = 14.3` | 2D PM | `0.0` |
| `gaia_pm` (Gaia DR4 PM) | 69 | 30,035 ($R_{\rm pix}\le 2{,}406''$, 99.95% AGIS) | — | — | `angle_deg = 14.3` | 2D PM | `0.0` |

- **Gate verification:** `CHECK_PACK_V2 PASS: $W/dr4std/pack_v2 (4 kinematic sets verified)` — passed both before and after swapping in `--hst-dir $W/dr4std/pack_v2/hst` (elliptical Gaia-DR4 HST pack, MD5 `7c0ccef94811d87295e5c075a2704291`). Verified MD5 manifest completeness, `angle_deg = 14.3`, `PSF = 0`, odd square PM grids, contiguous bin IDs, per-star PM parity ($r > 0.99$), `perspective_corrected = True`, LOSVD row sums within $10^{-6}$, canonical MGE MD5 (`5bf2db67caa18b3e82514ed910a56492`), and x-East LOS dipole parity.

### 4.1 Re-solve & Diff on Best Model `012_002` (Seed `4242`) — Gate 7.8 PASS

Exact per-dataset $\chi^2$ breakdown from [`resolve_diff_012.py`](file:///Users/pesmith/research/veldist/experiments/fitstat/node_workspace/jobs-prep/pack_v2_rescore/resolve_diff_012.py) (`construct_gram_and_rhs_blockwise(..., rhs_only=True, chi2_w=w)`):

| Component | Production Pack (`012_002`) | Pack v2 LOS-only (prod HST) | $\Delta\chi^2$ (LOS-only vs Prod) | Pack v2 Full (+ Ell. DR4 HST) | $\Delta\chi^2$ (Full vs LOS-only) | $\Delta\chi^2$ (Full vs Prod) |
|---|---:|---:|---:|---:|---:|---:|
| `veldist` (MUSE) | $4{,}433.98$ | $4{,}387.39$ | **$-46.58$** | $4{,}247.81$ | **$-139.58$** | **$-186.16$** |
| `hst_pm` | $493{,}098.70$ | $492{,}942.83$ | **$-155.87$** | $481{,}777.76$ | **$-11{,}165.08$** | **$-11{,}320.94$** |
| `lvm` | $1{,}887.06$ | *dropped* | *(dropped)* | *dropped* | — | *(dropped)* |
| `gaia_pm` | $53{,}328.98$ | $53{,}100.89$ | **$-228.09$** | $52{,}926.45$ | **$-174.44$** | **$-402.54$** |
| `rvs` | $1{,}386.09$ | $963.64$ | **$-422.44$** | $1{,}014.18$ | $+50.53$ | **$-371.91$** |
| **Total `kinchi2`** | **$553{,}257.75$** | **$550{,}646.19$** | **$-2{,}611.57$** | **$539{,}327.16$** | **$-11{,}319.02$** | **$-13{,}930.59$** |
| `intrinsic` (mass) | $31{,}713.52$ | $31{,}757.80$ | $+44.28$ | $31{,}191.80$ | **$-566.01$** | **$-521.73$** |
| **Total `chi2`** | **$585{,}848.34$** | **$583{,}152.56$** | **$-2{,}695.77$** | **$571{,}157.99$** | **$-11{,}994.57$** | **$-14{,}690.34$** |

**Key takeaways ([`resolve_diff_012_los_only.json`](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/resolve_diff_012_los_only.json), [`resolve_diff_012_full.json`](file:///Users/pesmith/research/veldist/experiments/fitstat/pack_v2/resolve_diff_012_full.json)):**
1. **LOS-only Pack v2 (isolating LVM drop + perspective/systemic/RVS fixes):** every surviving kinematic dataset improved. Beyond removing LVM's $1{,}887.06$, `kinchi2` dropped by a further **$-724.51$**: RVS dropped by $-422.44$, MUSE by $-46.58$, and even the two untouched PM datasets (`gaia_pm`: $-228.09$, `hst_pm`: $-155.87$) improved because dropping the mis-weighted LVM stopped distorting the NNLS orbit weights.
2. **Complete Pack v2 (+ elliptical Gaia-DR4 HST, Gate 7.8 PASS):** swapping in the elliptical Gaia-DR4 HST pack drove an additional **$-11{,}319.02$** drop in `kinchi2` (**$-11{,}994.57$** in total `chi2`). Crucially, the elliptical HST fix not only improved `hst_pm` by **$-11{,}165.08$** but simultaneously improved **untouched `gaia_pm` ($-174.44$), `veldist` MUSE ($-139.58$), and `intrinsic` mass ($-566.01$)** — direct evidence that the elliptical Gaia-DR4 HST proper motions are physically more consistent with the axisymmetric/triaxial orbit library and the other three datasets (`rvs` moved $+50.53$, well inside $\sigma_{\rm mc} \approx 170\text{–}300$, while remaining $-371.91$ better than Grid v1). Every single surviving component improved versus Grid v1 (`kinchi2`: $-13{,}930.59$, `chi2`: $-14{,}690.34$).

---

## 5. Not Checked / Open Items

- Did not check repeat-visit MUSE spectra (not on node) beyond the 7 MUSE–APOGEE HQ pairs.
- Did not re-fit the MGE with an explicit outer truncation at $R = 2{,}400''$ because $L(>2{,}400'') = 0.27\%$ is negligible; worth noting in Paper 1 text alongside the $5.8\sigma$ tidal-wing detection beyond $2{,}500''$.
- `$W/dr4std/pack_v2/` currently keeps raw `veldist` sigmas (for a clean Gate 7.8 baseline); if Track-1's zero-knob multinomial-floor A/B is adopted, a one-flag Pack v2b export can be generated from the same scripts and verified with `check_pack_v2.py`.
