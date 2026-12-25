# HST Mean-Field Proper Motion Covariance Audit & DYNAMITE Integration Blueprint

*Audit date: 2026-12-13 — covers `/Users/pesmith/research/omegaCen/dynamite_dataprep/`, `/Users/pesmith/research/omegaCen/HST_rotation/`, `/Users/pesmith/research/dynamite-fitstat/`, and `/Users/pesmith/research/veldist/docs/addback-uncertainty.md`.*

---

## 1. How the Mean Proper Motion Field Enters the Data Products

1. **HST PM add-back (`DS_PM_MODE=addback`):**
   - `HST_rotation/interpolate_1d_rotation_curve.ipynb` fits a **single global 5th-order axisymmetric polynomial** $\mu_{\rm tan}(r) = a r^5 + b r^4 + c r^3 + d r^2 + e r$ (`scipy.optimize.curve_fit`, `absolute_sigma=False`, $\chi^2/\mathrm{dof} = 31.5/27 = 1.168$) to 12 inner oMEGACat II rings (`rotation_profile.fits`, $r = 20.7''\text{–}340.9''$, stat-only errors `0.0078–0.0421 mas/yr`) + 20 outer Bianchini+2018 Gaia DR2 points ($258.6''\text{–}886.2''$, `0.016–0.021 mas/yr`).
   - Best-fit coefficients: `a = 6.85e-15, b = -1.923e-11, c = 2.143e-8, d = -1.188e-5, e = 2.997e-3` ($r$ in arcsec, $\mu_{\rm tan}$ in mas/yr; max $\pm 0.273\text{ mas/yr} = \pm 7.11\text{ km/s}$ at $D = 5494\text{ pc}$).
   - **`pcov` is discarded** when writing `HST_rotation/rotation_corrected_proper_motions.fits` (no uncertainty columns). `hst_veldist.ipynb` (Cell 4 lines 31–32) adds `(d_pmra, d_pmdec)` star-by-star before rotating by `PA_KIN = 104.3°`; per-star errors come solely from `(pmra_corrected_err, pmdec_corrected_err)` (Cell 16 lines 24–30).
   - `veldist2d.py::clip_uncertainties()` outputs marginal per-cell `PM_2dhist_sigma` with no add-back systematic inflation, and DYNAMITE `statistic: diag` treats all $1404 \times 529 \approx 7.4 \times 10^5$ cells as independent.
2. **Other kinematics datasets:**
   - **Gaia DR3/DR4 PM:** subtracts a single global 2D bulk vector (`(-3.2490, -6.7217) mas/yr` in DR4) + analytic perspective expansion; bulk-PM uncertainty not propagated.
   - **MUSE & Gaia DR4 RVS LOS:** subtracts a single scalar median RV; systemic-RV uncertainty not propagated.
3. **Quantified impact across the 1,404 HST apertures (`veldist/docs/addback-uncertainty.md` & `work/addback_unc.py`):**

| Scenario | Assumptions on 32-pt fit | Median $\sigma(v_{\rm add})$ [km/s] ($R < 30 / 30\text{–}100 / 100\text{–}200 / 200\text{–}300 / 300\text{–}380''$) | Total $\mathrm{Tr}(W^{1/2}\Sigma W^{1/2})$ (all 1404 / $R < 30''$) |
|---|---|---|---|
| **S0** (as run) | `curve_fit` default ($\chi^2/\mathrm{dof}=1.168$), stat only | `0.08 / 0.15 / 0.11 / 0.11 / 0.14` | `46` (top modes: `26.6, 18.5, 0.7`) / `0.28` |
| **S1** | `absolute_sigma=True`, stat only | `0.07 / 0.14 / 0.10 / 0.10 / 0.13` | `39` (`23, 16, 0.6`) / `0.24` |
| **S2** | S1 + `0.026 mas/yr` indep. syst./point | `0.17 / 0.34 / 0.29 / 0.27 / 0.30` | `264` (`173, 89, 1.9`) / `1.3` |
| **S3** | S1 + `0.026 mas/yr` common-mode/dataset | `0.16 / 0.38 / 0.46 / 0.43 / 0.39` | `582` (`560, 20, 1.5`) / `1.2` |
| **S4** | S1 + `0.010 mas/yr` common-mode/dataset | `0.10 / 0.23 / 0.26 / 0.23 / 0.22` | `184` (`164, 19, 1.0`) / `0.50` |

- **IMBH headline ($R < 30''$):** Total add-back covariance trace is **`≤ 1.3`** (`< 0.7%` of the IMBH signal) — **safe for Paper-1 IMBH inference**.
- **Global rotation / inclination / outer anisotropy:** Total trace reaches **`39–582`**, overwhelmingly concentrated in **2 global eigenmodes** with radial correlation length `~100–130″` (S0–S2) or `> 0.8` across the whole field (S3).

---

## 2. Exact Induced Covariance & Cleanest DYNAMITE Implementation

In 2D velocity-histogram space across all $A$ apertures ($K^2$ bins each), linearising the shift $\mathbf{h}_a(\mathbf{m}_a + \delta\mathbf{m}_a) \approx \mathbf{h}_a + \mathbf{D}_a \delta\mathbf{m}_a$ (using DYNAMITE's existing shift Jacobian $\mathbf{D}_a = \partial\mathbf{h}_a/\partial\mathbf{m}_a \in \mathbb{R}^{K^2 \times 2}$ from `kinematics.py::pm_shift_basis` or finite-differenced `pm_shift_matrix`) gives:
$$\delta\mathbf{h}_a = \mathbf{D}_a (\mathbf{J}_m)_a\, \delta\boldsymbol{\theta} \equiv \mathbf{U}_a \delta\boldsymbol{\theta}, \qquad (\mathbf{J}_m)_a = K\,\mathbf{u}_a (r_a^5, r_a^4, r_a^3, r_a^2, r_a) \in \mathbb{R}^{2\times 5},$$
inducing a **block-diagonal + global rank-5** covariance matrix:
$$\boldsymbol{\Sigma}_{\rm tot} = \mathbf{W}^{-1} + \mathbf{U}\boldsymbol{\Sigma}_\theta\mathbf{U}^T.$$

By the Woodbury identity (equivalently exact profiling over Gaussian-prior nuisance parameters $\delta\boldsymbol{\theta} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_\theta)$), marginalising $\delta\boldsymbol{\theta}$ reduces to **three tiny accumulators inside `construct_gram_and_rhs_blockwise`'s existing streamed aperture loop**:
$$\mathbf{B} = \sum_{a=1}^{A} \mathbf{U}_a^T W_a \mathbf{A}_a \in \mathbb{R}^{5 \times N_{\rm orb}}\;(<2\text{ MB}), \qquad \mathbf{H} = \boldsymbol{\Sigma}_\theta^{-1} + \sum_{a=1}^{A} \mathbf{U}_a^T W_a \mathbf{U}_a \in \mathbb{R}^{5\times 5}, \qquad \mathbf{r} = \sum_{a=1}^{A} \mathbf{U}_a^T (W_a \mathbf{d}_a - \mathbf{g}_a) \in \mathbb{R}^5,$$
followed by **one rank-5 Schur-complement downdate** right before ADMM:
$$\mathbf{P} \leftarrow \mathbf{P} - \mathbf{B}^T \mathbf{H}^{-1} \mathbf{B}, \qquad \mathbf{q} \leftarrow \mathbf{q} - \mathbf{B}^T \mathbf{H}^{-1} \mathbf{r}, \qquad b^2 \leftarrow b^2 - \mathbf{r}^T \mathbf{H}^{-1} \mathbf{r},$$
with best-fit nuisance shift recovered post-solve as $\widehat{\delta\boldsymbol{\theta}} = \mathbf{H}^{-1}(\mathbf{B}\mathbf{w} - \mathbf{r})$.

- **Properties:** `< 0.1%` runtime overhead, `< 2 MB` RAM, preserves PSD convexity of the NNLS QP, works identically for diagonal $\chi^2$ (`W_a = diag(1/sigma^2)`, `g_a = 0`) and `statistic: laplace` (`W_a = L_a L_a^T`), and generalizes with the exact same interface to a rank-2 global Gaia bulk-PM uncertainty (`U_a = D_a`) or rank-1 systemic RV uncertainty.
- **When to prefer Relative Mode instead:** For tests of non-axisymmetric/elliptical mean flow or a counter-rotating core (outside the 1D circular polynomial subspace), use DYNAMITE's already-implemented `relative: True` (`pm_recentre_mode: vp` in `weight_solvers.py::_solve_relative_vp`) + `RotationRows` (`hst_pm_rot_rows.ecsv`, optionally whitened by a 10×10 Cholesky factor if a correlated Gaia common-mode systematic is included).
