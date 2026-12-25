# 24 — Elliptical Gaia-DR4 mean-PM add-back for the HST pack (2026-12-17)

Plan: [14-elliptical-addback-plan.md](14-elliptical-addback-plan.md) with amendments from [16-dataprep-audit.md](16-dataprep-audit.md) (§Review of 14).
Code: `omegaCen` branch `feature/elliptical-addback` (`HST_rotation/elliptical_addback.py`, `run_dr4_xmatch_and_fits.py`, `run_dr4_cf_vs_agis_diag.py`, `run_final_fit_mocks_pinwheel.py`, `plot_elliptical_addback_report.py`; `dynamite_dataprep/rebuild_hst_veldist.py`), mirrored under `experiments/fitstat/node_workspace/addback_ell/` and `jobs-prep/`. All DR4 work ran on `astro-node-13`; no raw DR4 tables were copied to the laptop.

## Verdict

- **Adopted model: elliptical Gaia-DR4 add-back (`dr4_elliptical_v1`).** Fitted to $N = 12{,}095$ clean HST $\times$ Gaia DR4 cross-matched stars (1,646 DR4 AGIS across $R \le 420''$ plus 10,449 DR4 crowded-field stars at $R < 180''$ with Table C.1 magnitude bias, $s_{\rm CF} = 1.12$, and a free CF zero-point nuisance):
  $$q_k = 0.8504 \pm 0.0113, \qquad \mathrm{PA}_k = 108.64^\circ \pm 2.27^\circ, \qquad s = 0.1287\;\mathrm{mas\,yr}^{-1}.$$
  Elliptical rotation beats circular ($q_k = 1$) decisively both in-sample ($\Delta(2\ln L) = +164.4$) and out-of-sample on 8-fold angular-wedge spatial CV ($\Delta(2\ln L) = +202.1$, winning 6/8 wedges). A 6-knot cubic B-spline improves $2\ln L$ by only $+1.3$ over the 5-term polynomial for 4 extra parameters, confirming the polynomial is adequate.
- **Root-cause finding in Gaia DR4 crowded-field (`crowded_field_source`, CF) astrometry:**
  1. Raw CF proper motions carry a large magnitude-dependent bias ($\Delta\mu_E$ drifting from $+0.35$ at $G=10\text{--}15$ to $+0.85\;\mathrm{mas\,yr}^{-1}$ at $G=20\text{--}21.5$); the Table C.1 correction (`-0.097*G + 1.093`, `-0.038*G + 0.453`) flattens this to $\pm 0.02\;\mathrm{mas\,yr}^{-1}$ across all magnitudes.
  2. Even after Table C.1, direct star-by-star `DR4 - DR3/FPR` comparison (independent of HST, $N = 21{,}655$ CF vs $5{,}111$ AGIS) reveals a **$-0.108\;\mathrm{mas\,yr}^{-1}$ Dec offset** and a **spurious outer solid-body rotation excess in CF outside $180''$** ($\Delta\mu_{T,\mathrm{West}} = +0.034$ at $180\text{--}240''$, $+0.044$ at $240\text{--}300''$, $+0.080\;\mathrm{mas\,yr}^{-1}$ = $+2.1\;\mathrm{km\,s}^{-1}$ at $300\text{--}380''$). Inside $180''$, CF agrees with DR3/FPR within $+0.003\text{--}0.012\;\mathrm{mas\,yr}^{-1}$. DR4 AGIS matches DR3/FPR throughout ($\Delta\mu_T = +0.013\;\mathrm{mas\,yr}^{-1}$ at $300''$). Restricting CF to $R < 180''$ (where AGIS is crowded out) eliminates the outer bias and keeps $q_k$, $\mathrm{PA}_k$, and $V(m)$ stable across $R_{\rm CF,max} \in [120'', 180'']$ and under `blended == 0`.
- **Gate status (Gates 1–7):**
  - **Gate 1 (Regression):** PASS — $q_k = 1$ with legacy coefficients reproduces `rotation_corrected_proper_motions.fits` `d_pmra`/`d_pmdec` across all 1,475,096 finite stars to $\le 4.66 \times 10^{-15}\;\mathrm{mas\,yr}^{-1}$.
  - **Gate 2 (Mock recovery, 100 refits):** PASS — $q_k$ bias $-0.00043$ (68% coverage $0.63$), $\mathrm{PA}_k$ bias $+0.33^\circ$ (68% coverage $0.69$), median 68% coverage $0.66$ across all 12 parameters; circular-injected null test recovers $q_k = 0.9971 \pm 0.0170$.
  - **Gate 3 (Model comparison & spatial CV):** PASS — elliptical wins in-sample ($+164.4$) and 8-fold spatial CV ($+202.1$, 6/8 wedges).
  - **Gate 4 (Pinwheel test):** PASS — $m = 2$ elliptical radial residual drops from **$10.0\sigma$** (legacy 1D: $0.0393 \pm 0.0040\;\mathrm{mas\,yr}^{-1}$) and **$10.3\sigma$** (DR4 circular: $0.0406 \pm 0.0040$) to **$0.1\sigma$** (DR4 elliptical: $0.0004 \pm 0.0039\;\mathrm{mas\,yr}^{-1}$).
  - **Gate 5 (Physical sanity):** PASS (reported, not tuned) — $q_k = 0.850 \pm 0.011 > q' \approx 0.77 > \cos i = 0.721$ ($i = 43.9^\circ$), expected for a thick oblate rotator and consistent with DR3/FPR ($q = 0.852 \pm 0.014$). $\mathrm{PA}_k = 108.6^\circ \pm 2.3^\circ$ is within $1.9\sigma$ of $\mathrm{PA}_{\rm KIN} = 104.3^\circ$; pack axes stay pinned at $\mathrm{PA}_{\rm KIN} = 104.3^\circ$.
  - **Gate 6 (Reproduction + HST pack rebuild + frame checks):** PASS — Reproduction gate passed (bit-identical local SHA-256 input fingerprint; 16-bin node MCMC check: 0 `nstarbin` mismatches, $\max|\Delta\mathrm{PM\_2dhist}| = 2.47 \times 10^{-4}$, $\max|\Delta\text{mean}| = 0.042\;\mathrm{km\,s}^{-1}$). Full 1,406-bin `veldist2d` refit (`addback_veldist_n13`, 16 cores, 75.6 min) completed cleanly (610,821 stars, byte-identical `aperture.dat`/`bins.dat` asserted, `dynamite_frame.py --check` = `RESULT: consistent`, outer $R>150''$ median $v_{T,\mathrm{West}} = +6.982\;\mathrm{km\,s}^{-1}$ and $v_R = +0.051\;\mathrm{km\,s}^{-1}$, per-star parity `(0.999988, 0.999981)`) and is staged to `$W/dr4std/pack_v2/hst/`.
  - **Gate 7 (Star-level cross-pack consistency, 250–347″):** PASS — over 1,089 DR4 AGIS stars, residual against the new elliptical field is $\langle\Delta\mu_T\rangle = -0.0033 \pm 0.0046\;\mathrm{mas\,yr}^{-1}$ ($-0.09 \pm 0.12\;\mathrm{km\,s}^{-1}$, $0.7\sigma$; legacy was $+0.38\;\mathrm{km\,s}^{-1}$) and $\langle\Delta\mu_R\rangle = -0.0061 \pm 0.0046\;\mathrm{mas\,yr}^{-1}$ ($-0.16 \pm 0.12\;\mathrm{km\,s}^{-1}$, $1.3\sigma$).
  - **§4 Uncertainty propagation (1,406 apertures, 610,822 stars):** S1 statistical $\sigma(v_{\rm add}) = 0.10\text{--}0.13\;\mathrm{km\,s}^{-1}$ (6–10$\times$ below per-aperture statistical error). Total S1 trace $= 62.2$; at $R < 30''$ (24 apertures, 10,145 stars), S1 cost is **$0.49$ ($0.24\%$ of the $\sim 200$ IMBH signal)**, rising to $0.52\text{--}0.69$ ($0.26\text{--}0.34\%$) under the S4/S3 ($0.010\text{--}0.026\;\mathrm{mas\,yr}^{-1}$) Gaia systematic envelope. Add-back covariance stays out of Paper-1 $\chi^2$.

---

## 1. Local-correction kernel scale & Gate 1 (regression)

- **oMEGACat II local-correction kernel scale (Häberle+2024, ApJ 970, 192, §4.3):** a-posteriori corrections use the 50–150 nearest stars within $\Delta m < 0.5$ mag and radius $\le 600$ UVIS px ($24.0''$), adding $\sigma_{\rm corr} = 0.65 / \sqrt{150} = 0.053\;\mathrm{mas\,yr}^{-1}$ (verified in `astrometry.fits`: median $\sqrt{\sigma_{\rm corr,err}^2 - \sigma_{\rm raw,err}^2} = 0.0539\;\mathrm{mas\,yr}^{-1}$). Measured directly from `rmax_correction_stars` in `astrometry.fits`: overall median $8.7''$ (p5 $5.3''$, p95 $18.7''$, max $24.0''$); in our matched base sample, median $10.7''$ (p5 $6.8''$, p95 $17.5''$, max $24.0''$). Any smooth global field varying on scales $\gg 24''$ (our 5-term polynomial over $0\text{--}420''$) is unaffected by local-correction filtering.
- **Gate 1 (regression, `test_elliptical_addback.py` and `run_dr4_xmatch_and_fits.py`):** Evaluating `eval_elliptical_field_west` at $q_k = 1$ with `LEGACY_POLY_COEFFS` and arbitrary $\mathrm{PA}_k \in \{0^\circ, 37^\circ, 104.3^\circ\}$ on all 1,475,096 finite rows of `astrometry.fits` reproduces `rotation_corrected_proper_motions.fits` `d_pmra` and `d_pmdec` with $\max|\Delta d_{\rm pmra}| = 4.66 \times 10^{-15}\;\mathrm{mas\,yr}^{-1}$ and $\max|\Delta d_{\rm pmdec}| = 3.14 \times 10^{-15}\;\mathrm{mas\,yr}^{-1}$.

---

## 2. HST $\times$ Gaia DR4 cross-match and DR4 CF vs. AGIS diagnosis

Source tables on node: `pesmith/dr4_gc/data/NGC_5139/gaia_source_cone.parquet` (fetched from public ESA Gaia DR4 S3 bulk parquet, 481,399 finite-PM sources within $450''$, `ref_epoch = 2017.5`), `pesmith/data/oMEGACat/merged.parquet` (MD5 `d23f3476bd343e92a260e6b4cf67cabf`, exact row match to `astrometry.fits`, 1,384,065 finite-PM stars within $420''$).

- **Epoch propagation & 1-to-1 match (`xmatch_hst_dr4.parquet`, stays on node):** Fitting $(x_{\rm HST} - x_{\rm DR4})$ vs. $\mu_{\rm DR4}$ on 606 bright AGIS stars ($G < 16.5$) gives $\Delta t = -5.7684\;\mathrm{yr}$ ($t_{\rm HST,eff} = 2011.73$) plus bulk offset $(+30.84, +61.86)\;\mathrm{mas}$ (total bulk shift from 2017.5 to the 2002.5 master frame), with RMS $3.54\;\mathrm{mas}$. Propagating all DR4 sources to $t_{\rm HST,eff}$ and requiring mutual nearest-neighbour matching within $30\;\mathrm{mas}$ with no second neighbour inside $30\;\mathrm{mas}$ yields **250,556 clean 1-to-1 matches** (560 non-mutual and 623 duplicate/ambiguous pairs rejected; separation p50 $10.14$, p90 $23.90$, p99 $29.29\;\mathrm{mas}$).
- **Bulk & perspective handling:** Identical to `gaia_dr4_veldist.ipynb` (`MU_BULK = (-3.2490, -6.7217)` mas/yr, tangent-plane Jacobian on $(\mu_\alpha^*, \mu_\delta)$ and its full $2\times 2$ covariance, analytic perspective expansion with $D = 5.494\;\mathrm{kpc}$ and $v_{\rm sys,LOS} = 232.9\;\mathrm{km\,s}^{-1}$).
- **AGIS vs. CF root-cause diagnosis (`phase1b_diag.json`, Fig. 1a):**

| Sample (DR4 $-$ DR3/FPR, `gaia_hq_flag==1`) | $R = 0\text{--}60''$ | $60\text{--}120''$ | $120\text{--}180''$ | $180\text{--}240''$ | $240\text{--}300''$ | $300\text{--}380''$ | Linear rot. at $300''$ | Const. $(\Delta\mu_E, \Delta\mu_N)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DR4 AGIS** ($N=5{,}111$) $\Delta\mu_{T,\mathrm{West}}$ | $-0.0354$ | $-0.0002$ | $-0.0314$ | $+0.0138$ | $+0.0063$ | $+0.0082$ | $+0.0130$ | $(+0.009, -0.027)$ |
| **DR4 CF (Table C.1)** ($N=21{,}655$) $\Delta\mu_{T,\mathrm{West}}$ | $+0.0034$ | $+0.0121$ | $+0.0092$ | **$+0.0341$** | **$+0.0440$** | **$+0.0803$** | **$+0.0444$** | $(+0.006, -0.108)$ |

All values in $\mathrm{mas\,yr}^{-1}$. Including outer CF ($R > 180''$) pulls $V(300'')$ up to $0.33\text{--}0.38\;\mathrm{mas\,yr}^{-1}$ and twists $\mathrm{PA}_k$ to $114^\circ\text{--}122^\circ$, conflicting with both DR4 AGIS ($103^\circ\text{--}106^\circ$) and DR3/FPR ($104^\circ\text{--}110^\circ$). Using DR4 AGIS across $R \le 420''$ (`hst_pm_hq_flag==1`, `unreliable_astrometry!=1`, `ruwe<1.4`, `visibility_periods_used>=10`, no blending or IPD cut) plus inner DR4 CF at $R < 180''$ (`Table C.1`, $s_{\rm CF} = 1.12$, $e_{\rm DR4} < 0.5\;\mathrm{mas\,yr}^{-1}$, with a free CF zero-point nuisance $\delta\mu_{\rm CF}$) gives complete radial coverage ($0\text{--}380''$) without the outer-CF rotation bias.

![CF vs AGIS and rotation profile](../../experiments/fitstat/figs/addback_ell/fig1_cf_vs_agis_and_vcurve.png)

---

## 3. ML fits, sensitivity sweep, spatial CV, and Gate 2 mocks

Results from `experiments/fitstat/node_workspace/addback_ell/out/phase2_final_summary.json` (iterative $5\sigma$ Mahalanobis clip removes 8 of 12,103 stars):

| Variant | $N_{\rm used}$ (AGIS / CF) | $q_k$ | $\mathrm{PA}_k$ [deg] | $s$ [mas/yr] | $\Delta(2\ln L)$ | $V_{\rm ell}(100, 200, 300'')$ [mas/yr] |
|---|---:|---:|---:|---:|---:|---|
| `r_cf_120` | 6,581 (1,646 / 4,935) | $0.8526 \pm 0.0134$ | $106.12 \pm 2.77$ | 0.1308 | $+117.2$ | `0.1955, 0.2945, 0.2999` |
| `r_cf_150` | 9,105 (1,646 / 7,459) | $0.8558 \pm 0.0123$ | $106.10 \pm 2.60$ | 0.1303 | $+130.7$ | `0.1939, 0.2889, 0.2997` |
| **`r_cf_180_primary`** | **12,095 (1,646 / 10,449)** | **$0.8504 \pm 0.0113$** | **$108.64 \pm 2.27$** | **0.1287** | **$+164.4$** | **`0.1930, 0.2902, 0.3010`** |
| `r_cf_180_no_cfoff` | 12,094 (1,645 / 10,449) | $0.8470 \pm 0.0113$ | $108.69 \pm 2.23$ | 0.1285 | $+171.9$ | `0.1932, 0.2908, 0.3006` |
| `r_cf_180_blended0` | 11,151 (1,641 / 9,510) | $0.8475 \pm 0.0116$ | $108.34 \pm 2.29$ | 0.1290 | $+162.9$ | `0.1906, 0.2876, 0.3016` |
| `r_cf_210` | 15,244 (1,646 / 13,598) | $0.8478 \pm 0.0104$ | $110.80 \pm 2.05$ | 0.1281 | $+196.5$ | `0.1926, 0.2969, 0.3046` |
| `r_cf_all_cfoff` ($R<420''$) | 22,415 (1,645 / 20,770) | $0.8547 \pm 0.0089$ | $110.27 \pm 1.86$ | 0.1242 | $+243.2$ | `0.1914, 0.3005, 0.3153` |

- **Adopted `dr4_elliptical_v1` parameters** (`R_SCALE = 300"`):
  - Scaled polynomial $c_1\dots c_5 = (+0.5250, +1.0082, -2.9765, +2.3879, -0.6435)\;\mathrm{mas\,yr}^{-1}$;
  - $q_k = 0.8504 \pm 0.0113$, $\mathrm{PA}_k = 108.64^\circ \pm 2.27^\circ$, $s = 0.1287\;\mathrm{mas\,yr}^{-1}$;
  - Nuisances (not added back): AGIS bulk $(-0.0185, -0.0124)$, CF relative offset $(+0.0044, +0.0294)\;\mathrm{mas\,yr}^{-1}$.
- **Model checks:**
  - **Spatial 8-fold CV (Gate 3):** Held-out $\Delta(2\ln L) = +202.1$ (elliptical wins 6/8 angular wedges; Fig. 3b).
  - **B-spline fallback (6 internal knots on $0\text{--}420''$):** $\Delta(2\ln L) = +1.31$ for 4 extra parameters ($q_k = 0.8513$, $\mathrm{PA}_k = 108.49^\circ$). Polynomial kept.
  - **$m = 0$ radial expansion nuisance:** $\alpha_{\rm rad}(300'') = -0.0062 \pm 0.0037\;\mathrm{mas\,yr}^{-1}$ ($1.7\sigma$, $\Delta(2\ln L) = 2.88$), consistent with zero. Not added back.
  - **Radial flattening slope check:** $q(m) = 0.944 - 0.130 (\pm 0.041)(m/300'')$ ($\Delta(2\ln L) = 10.7$), physically consistent with $\omega$ Cen's rounder core and flatter $2\text{--}5'$ light profile. Not adopted because global $q_k$ already removes the $m = 2$ residual to $0.1\sigma$.
- **Gate 2 (100-mock recovery, Fig. 3a):** On the exact 12,095 star positions and error covariances, 100 elliptical injections yield unbiased recovery ($q_k$ bias $-0.00043$, 68% coverage $0.63$; $\mathrm{PA}_k$ bias $+0.33^\circ$, 68% coverage $0.69$; median 68% coverage across all 12 parameters $= 0.66$; empirical/pcov SD ratio $0.87\text{--}1.15$). Injecting the circular model ($q_k = 1$) and fitting elliptical (40 mocks) yields $q_k = 0.9971 \pm 0.0170$.

![Gate 2 mock recovery and Gate 3 spatial CV](../../experiments/fitstat/figs/addback_ell/fig3_mock_recovery_and_cv.png)

---

## 4. Gate 4 (Pinwheel test) and Gate 7 (Cross-pack consistency)

- **Gate 4 (Pinwheel test, $60'' \le R \le 360''$, Fig. 2):** Weighted $m = 2$ Fourier amplitude of residuals $\Delta\mu - \mathrm{model}$:

| Model | $A_{2}$ in $\mu_{R,\rm circ}$ [mas/yr] | $A_{2}$ in $\mu_{R,\rm ell}$ [mas/yr] | $A_{2}$ in $\mu_{T,\rm ell}$ [mas/yr] |
|---|---:|---:|---:|
| Legacy 1D add-back | $0.0411 \pm 0.0039$ ($10.6\sigma$) | $0.0393 \pm 0.0040$ ($10.0\sigma$) | $0.0273 \pm 0.0041$ ($6.7\sigma$) |
| DR4 Circular ($q_k = 1$) | $0.0411 \pm 0.0039$ ($10.6\sigma$) | $0.0406 \pm 0.0040$ ($10.3\sigma$) | $0.0254 \pm 0.0041$ ($6.2\sigma$) |
| **DR4 Elliptical ($q_k = 0.850$)** | **$0.0010 \pm 0.0041$ ($0.2\sigma$)** | **$0.0004 \pm 0.0039$ ($0.1\sigma$)** | **$0.0028 \pm 0.0038$ ($0.7\sigma$)** |

![Pinwheel residual maps](../../experiments/fitstat/figs/addback_ell/fig2_pinwheel_residuals.png)

- **Gate 7 (Star-level cross-pack consistency at $250\text{--}347''$, doc 16 amendment):** Evaluated on $N = 1{,}089$ cross-matched DR4 AGIS stars (mean error $0.0046\;\mathrm{mas\,yr}^{-1} = 0.12\;\mathrm{km\,s}^{-1}$):
  - Legacy 1D: $\langle\Delta\mu_T\rangle = +0.0146\;\mathrm{mas\,yr}^{-1}$ ($+0.38 \pm 0.12\;\mathrm{km\,s}^{-1}$, $3.1\sigma$); $\langle\Delta\mu_R\rangle = -0.0049\;\mathrm{mas\,yr}^{-1}$ ($-0.13\;\mathrm{km\,s}^{-1}$).
  - **DR4 Elliptical:** $\langle\Delta\mu_T\rangle = -0.0033\;\mathrm{mas\,yr}^{-1}$ (**$-0.09 \pm 0.12\;\mathrm{km\,s}^{-1}$, $0.7\sigma$**); $\langle\Delta\mu_R\rangle = -0.0061\;\mathrm{mas\,yr}^{-1}$ (**$-0.16 \pm 0.12\;\mathrm{km\,s}^{-1}$, $1.3\sigma$**).

---

## 5. Uncertainty propagation (§4, 1,406 HST apertures / 610,822 stars)

Propagating the $7 \times 7$ field `pcov` via the exact Jacobian $J_b = \partial(v_{{\rm add},E}, v_{{\rm add},N})/\partial\theta$ onto the 1,406 production HST apertures ($K_{\rm kms} = 26.0441\;\mathrm{km\,s}^{-1}/(\mathrm{mas\,yr}^{-1})$ at $D = 5.494\;\mathrm{kpc}$):

| Radial range | $R < 30''$ | $30\text{--}100''$ | $100\text{--}200''$ | $200\text{--}300''$ | $300\text{--}380''$ |
|---|---:|---:|---:|---:|---:|
| DR4 Elliptical S1 $\sigma(v_{\rm add})$ [km/s] | 0.101 | 0.117 | 0.113 | 0.118 | 0.127 |
| Per-aperture stat. error $\sigma/\sqrt{N_b}$ [km/s] | 0.994 | 0.925 | 0.819 | 0.721 | 0.693 |

- **Likelihood cost $\mathrm{Tr}(W^{1/2}\Sigma W^{1/2})$:**
  - **S1 (statistical `pcov`):** all 1,406 apertures $= 62.2$ (top 3 modes: $18.2, 12.8, 10.6$); **$R < 30''$ (24 apertures, 10,145 stars) $= 0.49$ ($0.24\%$ of the $\sim 200$ IMBH signal)**.
  - **S4 (+0.010 mas/yr common-mode systematic):** all $= 174.2$; **$R < 30'' = 0.52$ ($0.26\%$)**.
  - **S3 (+0.026 mas/yr common-mode systematic):** all $= 819.4$; **$R < 30'' = 0.69$ ($0.34\%$)**.

---

## 6. HST pack rebuild, reproduction gate, and staging to `pack_v2/hst/`

- **FITS table (`$W/addback_ell/out/addback_ell_dr4.fits`):** 1,482,835 rows aligned with `merged.parquet`, explicit columns `d_pmx_west`, `d_pmy_north`, `d_pmra_east`, `d_pmdec_north`, `m`, and full `popt`/`pcov`/`s`/`CODEHASH` in FITS metadata. Verified $\mathrm{median}\,\mu_{T,\mathrm{West}}(R > 150'') = +0.273\;\mathrm{mas\,yr}^{-1} > 0$.
- **Reproduction gate (old add-back):**
  1. Local SHA-256 input fingerprint of `rebuild_hst_veldist.py --mode old` matches `hst_veldist_solvers_cache.pkl` bit-identically (`27afe387803d883d6b927ce46466f86efdbd0171364f384d325c47bbaeccb7b2`, 610,846 stars across 1,406 bins).
  2. Node 16-bin strided NUTS refit (`addback_repro16b_n13`, 8 cores, 95.7 s): 0 `nstarbin` mismatches, $\max|\Delta\mathrm{PM\_2dhist}| = 2.47 \times 10^{-4}$, $\max|\Delta\mathrm{PM\_2dhist\_sigma}| = 2.91 \times 10^{-4}$, $\max|\Delta\langle\mathrm{pm}_1\rangle| = 0.033\;\mathrm{km\,s}^{-1}$, $\max|\Delta\langle\mathrm{pm}_2\rangle| = 0.042\;\mathrm{km\,s}^{-1}$, $\max|\Delta\sigma| = 0.042\;\mathrm{km\,s}^{-1}$ (cross-arch x86\_64 vs. arm64 NUTS MC noise).
- **Full 1,406-bin `veldist2d` refit (`addback_veldist_n13`, 16 cores, wall time $4{,}537.5\;\mathrm{s} = 75.6\;\mathrm{min}$):**
  - **Settings & geometry invariance:** $K = 23$, grid width $165.6128\;\mathrm{km\,s}^{-1}$, per-star sharpened CSR rows preserved, selection unchanged; 1,406 / 1,406 bins solved across 610,821 stars (1 grid-boundary star shifted across the velocity box edge by the sub-$\mathrm{km\,s}^{-1}$ add-back update; `nstarbin_diff_vs_prod = 1`). `hst_veldist_aperture.dat` (MD5 `4d74f923eff102951fca66a5be24cfd2`) and `hst_veldist_bins.dat` (MD5 `4bd6171169694969709ad3f219f44da2`) asserted byte-identical to production.
  - **Frame & sign checks (§5):** `dynamite_frame.py --check` returns `RESULT: consistent` (`angle_deg = 14.300` across MUSE, LVM, HST, Gaia). Outer ($R > 150''$) star-level sign check: $\mathrm{median}\,v_{T,\mathrm{West}} = +6.982\;\mathrm{km\,s}^{-1}$, $\mathrm{median}\,v_{T,\mathrm{East}} = -6.982\;\mathrm{km\,s}^{-1}$, $\mathrm{median}\,v_R = +0.051\;\mathrm{km\,s}^{-1}$. Per-star parity correlation with histogram moments: `(0.999988, 0.999981)`.
  - **Per-bin old-vs-new diff (1,406 bins, `pack_diff_bins.json`, Fig. 4b):** Mean velocities shift cleanly by $\sim 0.6\text{--}0.7\;\mathrm{km\,s}^{-1}$ RMS (reflecting the removed $m = 2$ circular-add-back residual and the DR4 velocity scale), while dispersions are invariant to $\sim 0.025\;\mathrm{km\,s}^{-1}$ RMS ($\max|\Delta\mathrm{PM\_2dhist}| = 6.09 \times 10^{-3}$, $\max|\Delta\mathrm{PM\_2dhist\_sigma}| = 2.18 \times 10^{-3}$):

| Moment difference (New $-$ Old) | Median [km/s] | RMS [km/s] | p95 $|\Delta|$ [km/s] | Max $|\Delta|$ [km/s] |
|---|---:|---:|---:|---:|
| $\Delta\langle\mathrm{pm}_1\rangle$ | $+0.017$ | $0.691$ | $1.021$ | $1.849$ |
| $\Delta\langle\mathrm{pm}_2\rangle$ | $-0.039$ | $0.590$ | $0.900$ | $1.092$ |
| $\Delta\sigma_1$ | $+0.0016$ | $0.024$ | — | $0.099$ |
| $\Delta\sigma_2$ | $-0.0003$ | $0.025$ | — | $0.472$ |

- **Staged to `$W/dr4std/pack_v2/hst/`** (production pack `$W/dr4std/grid/input/NGC5139_dr4grid_xeast/` untouched):
  - `hst_veldist_pm_2dhist.npz` (129 MB, MD5 `7c0ccef94811d87295e5c075a2704291`)
  - `hst_veldist_aperture.dat` (MD5 `4d74f923eff102951fca66a5be24cfd2`, byte-identical)
  - `hst_veldist_bins.dat` (MD5 `4bd6171169694969709ad3f219f44da2`, byte-identical)
  - `addback_ell_dr4.fits` (57 MB) and `rebuild_summary.json`

![Uncertainty propagation and HST pack diff](../../experiments/fitstat/figs/addback_ell/fig4_uncertainty_and_pack_diff.png)

## Not checked

- DYNAMITE best-model and `audit_reg` pair re-solve on pack v2 (Gate 7.8): owned by the coordinator once Track 3 assembles pack v2.
- DYNAMITE best-model residual map $m = 2$ comparison before/after (part 2 of Gate 4): waits on the Gate 7.8 DYNAMITE re-solve on pack v2.
- Root instrumental cause inside ESA's Gaia DR4 SIF pipeline of the $+0.044\text{--}0.080\;\mathrm{mas\,yr}^{-1}$ CF outer rotation excess beyond $180''$ (diagnosed empirically via star-by-star DR4 $-$ DR3/FPR and flagged to Track 3).
- Sensitivity packs shifted by $\pm 1\sigma$ along the leading covariance mode (§4 optional, only needed if outer rotation/anisotropy carries a formal add-back error budget).
