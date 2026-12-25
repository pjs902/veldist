# Independent Adversarial Audit Report (Local Half) — ω Cen Gaia DR4 DYNAMITE / Active-GP / Goold+26 / `dynamite-turbo`

**Date:** 2026-12-15  
**Scope:** Strictly read-only audit of all locally available code, saved posteriors, diagnostic JSONs, data-prep pipelines, and benchmark artifacts in `/Users/pesmith/research/veldist`, `/Users/pesmith/research/omegaCen`, `/Users/pesmith/research/dynamite`, `/Users/pesmith/research/dynamite_analysis`, and scratch artifacts (no SSH to MPCDF nodes).  
**Verification scripts written & executed:**  
- [`audit_pillar1_gp.py`](file:///Users/pesmith/.gemini/antigravity-cli/brain/93ff92ad-8761-483f-b94f-be5d2dca821c/scratch/audit_20261215/audit_pillar1_gp.py)  
- [`audit_pillar2_vesc.py`](file:///Users/pesmith/.gemini/antigravity-cli/brain/93ff92ad-8761-483f-b94f-be5d2dca821c/scratch/audit_20261215/audit_pillar2_vesc.py)  
- [`audit_pillar4_kamann.py`](file:///Users/pesmith/.gemini/antigravity-cli/brain/93ff92ad-8761-483f-b94f-be5d2dca821c/scratch/audit_20261215/audit_pillar4_kamann.py)

---

## Executive Trust Ledger

| Claim / Component | Verdict | Trust Level | Primary Basis & Critical Caveat |
|---|---|:---:|---|
| **Core data-prep & coordinate frames** (`dynamite_frame.py`, `veldist`, `gaia_dr4`, `D=5.494 kpc`) | **SOUND** | **HIGH** | Right-handed x-East conversion, `pm2` vy-flip, and `D=5.494 kpc` are rigorously asserted and consistent across HST PM, Gaia DR4 PM, MUSE, LVM, and RVS. Gaia DR4 `veldist` 2D histograms match raw star-by-star `profile_dr4_pm.ecsv`. |
| **Goold+26 fast-star table transcription** (`fast_stars_goold26.ecsv`) | **SOUND (1 minor D mismatch)** | **HIGH** | All 10 NIRSpec stars match `arXiv:2612.17784` Table 1 to `<0.016 km/s` and `<0.0001"`; reproduces `M_BH,min = 16,578 Msun` (NW) and `34,747 Msun` (AvdM10) at `v_cl = 62 km/s`. Minor: `v2d` uses `5.43 kpc` while DYNAMITE uses `5.494 kpc` (`-1.18%` on `v2d`, `-2%` on `M_BH,min`). |
| **Outer Gaia DR4 anisotropy & `R=200–700"` dispersion overshoot** | **REAL PHYSICS (diagnostic scripts have 2 bugs)** | **HIGH (physics) / MEDIUM (numbers)** | Model overshoots MUSE (`+7.4–9.5%`), LVM (`+6.7%`), Gaia PM (`+12.6%`), and RVS (`+8.1%`) across `R=150–700"`, and overshoots Gaia `sigR` by `+10–15%` to `2100"` even in `gaia_only` mode. However, `gaia_anisotropy_feasibility.py` has a **confirmed `14.3°` PA misalignment bug** AND an **interlaced-tube orbit-index bug**. |
| **Kamann logistic $M/L(r)$ NNLS construction** (`build_logistic_mge_table` + DYNAMITE `mge_pot != mge_lum`) | **MOSTLY SOUND (1 code bug + 1 oblate caveat)** | **MEDIUM–HIGH** | DYNAMITE `mge_pot != mge_lum` semantics verified safe (`ml` scales `mge_pot`; `intrinsic_masses`/`projected_masses` stay fixed to `mge_lum`). NNLS reproduces spherical $\Upsilon(r)$ to `0.25–0.69%`, $M(<r)$ to `<1.7%`. **Bug:** `effective_ml_profile_3d` and staged v4 blueprint omit `L_weights` (`5–9%` error). **Physics caveat:** upweighting flattened G09 (`q_intr=0.472`) induces an `11–13%` pole-to-equator $M/L$ anisotropy at `200–350"`. |
| **`71–74 km/s` vs `62 km/s` cluster $v_{\rm esc}$ & `EscapeFeasibility` lower bounds** | **EXPLAINED — SYSTEMATICALLY BIASED LOW** | **MEDIUM** | Exact 4-part decomposition explains `+12.4 km/s`: `007_001` sBH (`+8.6 km/s`, 69% of gap), missing Milky Way tidal truncation at $r_t \approx 2800''$ (`+3.1–3.4 km/s`; $\sqrt{2\Phi(r_t)} = 20.96\text{ km/s}$), triaxial flattening (`+3.3 km/s`), and higher DR4 $M_\star = 3.81\times 10^6 M_\odot$ (`+2.2 km/s`). **Three stacked biases push $M_{\rm BH}$ lower bounds DOWN:** (1) no tidal truncation (`-6–8%`), (2) `z=0` 2D projected $R$ instead of 3D LOS-marginalized $r$ (`-34–40%`), (3) `escape_mode="hard"` `2σ` cliff instead of soft Bayesian `log P_bound` (`-20%`). |
| **Active-GP + `pocoMC` Surrogate Posteriors (`N=64`, `N=69`) & `T=2000`** | **FRAGILE / OVER-INTERPRETED** | **LOW–MEDIUM** | (1) **NO IMBH detection from bulk kinematics alone** (`kin_only` piles `18.2%` against the `3.16k` prior floor and is flat from `3.2k–12k`). (2) **Un-priored GP noise can collapse to `~35–41`** (`GreaterThan(1e-4)` variance floor) + 100× heteroscedasticity in `log1p` space biases basin LOO predictions high by `+0.85 to +1.08σ` (`007_001` LOO error `+7,200`, `z = +3.26`!). (3) Uniform `T=2000` is heuristic (`~1.6×` van den Bosch $\sqrt{2 N_{\rm obs}} = 1,263$) and **effectively erases all 3 LOS datasets** (`1.33%` of `chi2_kin` vs `88.1%` HST PM). (4) Saved `goold26_nw`/`avdm10` runs used a **hard 2σ cliff**, NOT soft Bayesian `log P_bound`. |
| **Counterfactual `cf01_mbh_100` (`Δkinchi2 = −5,480`)** | **NO LOCAL SCRIPT BUG FOUND — NEEDS REMOTE DIFF** | **PENDING REMOTE** | `run_counterfactual_batch.py` has no unit, `m-bh`, `ml`, `sbh`, or config bug locally. `D=5.25` PM rescaling is valid (sum-normalized histograms, though `sbh` mass scales by `-8.7%`). Explaining `-5,480` requires remote `diff_cf01_vs_701.json` and `config_turbo_v3.yaml` parity audit. |
| **`dynamite-turbo v4` Roadmap (`TIER1_TIER3_V4_ROADMAP.md`)** | **MIXED (PART VERIFIED, PART EXTRAPOLATED)** | **MEDIUM** | `DPRKN8_v2_hoist` E2E (`1.70×` CPU, `2.60×` `nfcn`, `0` retries) was verified ONLY at **`dithering=1`** (`Δchi2_tot = +7,079.5`!), while `v4_patches/dprkn_integrators.f90` uses **PI control**. Tier 1A zero-copy PM packer (`36.16×`, `-335 s/solve`) is a **synthetic microbenchmark** (`n_v=484`, not `529`), not yet wired into `weight_solvers.py`. Full `v4` `7.0–7.5 CPU-h/model` is a projection. |

---

## Top Red Flags (Ranked by Scientific Severity)

1. **[CRITICAL — Statistics / GP Surrogate] GP noise collapse mechanism (`~35–41`) + severe basin LOO bias (`z = +3.26` at `007_001`) + uniform `T=2000` erasing LOS data** (`active_gp_inference.py`).
2. **[CRITICAL — Physics / IMBH Mass] Three stacked downward biases in `EscapeFeasibility` + 8/12 "fast stars" already bound without an IMBH at `007_001`'s `74.4 km/s` potential** (`escape.py`, `fast_stars_goold26.ecsv`, `goold26_posterior_N69`).
3. **[HIGH — Code Bug] `14.3°` PA-frame misalignment bug in `gaia_anisotropy_feasibility.py`** (injects fake `+1.65 km/s` radial expansion `vR`, attenuates `|sigT/sigR - 1|` by `12.2%`) + **interlaced-tube orbit-slicing bug** (`0:15000` is inner energy shells, NOT `tube_pos`) + **projected-mass $\chi^2$ accounting mismatch** (`+544 to +1,010`).
4. **[MEDIUM — Code Bug + Physics Caveat] `kamann_logistic_ml.py` omits `L_weights` in `effective_ml_profile_3d` and v4 blueprint (`5–9%` error)** + scalar MGE scaling induces an **`11–13%` pole-to-equator $M/L$ anisotropy** via flattened Gaussian G09 (`q_intr=0.472`).
5. **[MEDIUM — Engineering / Verification] `dynamite-turbo v4` numbers mix `dithering=1` E2E (`hoist`, not `PI`) with synthetic Tier 1A microbenchmarks (`n_v=484`), and `part1_table_audit.json` shows `1.37B` `rmin_hits` on Turbo v3 (`iter6`) vs `0` on Legacy (`iter 0..5`)** — must verify `interpolpot` parity on node.

---

## Detailed Pillar-by-Pillar Audit

### Pillar 1: Active-GP + `pocoMC` Surrogate & Tempering Integrity
**Primary files audited:** `experiments/fitstat/inference/active_gp_inference.py`, `dr4grid_posterior_N64/{vesc_off_T2000,vesc_on_T2000}/*`, `goold26_posterior_N69/{kin_only,goold26_nw,goold26_avdm10}/*`.

#### 1.1 Why `inferred_noise_chi2_at_1k` Collapses to `~35` (Root Cause Proven)
In `active_gp_inference.py:380-384`:
```python
lik = GaussianLikelihood(noise_constraint=GreaterThan(1e-4))
cov = ScaleKernel(MaternKernel(nu=self.nu, ard_num_dims=ndim))
gp = SingleTaskGP(X_t, g_t, covar_module=cov, likelihood=lik, outcome_transform=Standardize(m=1))
```
1. **BoTorch's default priors are silently stripped:** In BoTorch `SingleTaskGP`, passing an explicit `likelihood=` and `covar_module=` **overrides and removes** BoTorch's default `GammaPrior`/`LogNormalPrior` on both observation noise and ARD lengthscales, leaving an unregularized MLE objective. Look at the ARD lengthscales already in `N=64` and `N=69`: `rscale-sbh` diverged to `2,187` / `1,866`!
2. **Exact origin of the `~35` floor:** `noise_constraint=GreaterThan(1e-4)` constrains the noise *variance* in `Standardize(m=1)`-normalized warped space `g = log1p(dy / 2000)`. Therefore the minimum possible inferred $\chi^2$ noise at $\Delta\chi^2 = 1000$ is:
   $$\sigma_{\chi^2,\min}(1000) = (2000 + 1000) \cdot g_{\rm std} \cdot \sqrt{10^{-4}} = 30 \cdot g_{\rm std}.$$
   At `N=64`, $g_{\rm std} = 1.358 \implies \sigma_{\chi^2,\min} = \mathbf{40.7}$ (and as more basin points lower $g_{\rm std}$ to `~1.17`, it hits **exactly `35.1`**!). Once the GP shrinks one ARD lengthscale to interpolate local MC noise spikes in a dense basin, un-priored MLL drives `likelihood.noise` straight into the `1e-4` floor.
3. **Severe 100× heteroscedasticity of additive MC noise under `log1p`:** Orbit-library replica noise is approximately additive in $\chi^2$ ($\sigma_{\chi^2} \approx 880\text{–}1,300$, varying by `<10%` across `555k–650k`). Under `g = log1p(dy / 2000)`:
   $$\sigma_g(\Delta\chi^2) \approx \frac{\sigma_{\chi^2}}{2000 + \Delta\chi^2} = \begin{cases} 0.650 & \Delta\chi^2 = 0 \\ 0.186 & \Delta\chi^2 = 5{,}000 \\ 0.013 & \Delta\chi^2 = 100{,}000 \\ 0.004 & \Delta\chi^2 = 300{,}000 \end{cases}$$
   A single homoscedastic `GaussianLikelihood` cannot represent this 100× range:
   - Either high-$\Delta\chi^2$ wall points pull `noise` down toward the floor (`~35`), causing overfitting of basin MC noise,
   - Or (as in `N=64`/`N=69`, where `noise_std_g = 0.488 / 0.424`) it implies absurd noise `~43,000–128,000` on the outer walls while **over-smoothing the basin floor**.
4. **Smoking gun in saved `loo_diagnostics.json`:**
   - `N=64` `basin_10k` (`n=13`): `rmse_dy = 7,674`, `med_abs_dy = 5,651`, **`z_g_mean = +1.08`**! The best model (`dy = 0`) is LOO-predicted at `+7,610 ± 5,596` (`z_g = +2.70`).
   - `N=69` `basin_10k` (`n=10`): `rmse_dy = 4,744`, `med_abs_dy = 3,775`, **`z_g_mean = +0.85`**! Best model `007_001` (`dy = 0`) is LOO-predicted at `+7,200 ± 4,302` (**`z_g = +3.26`**); 2nd-best (`dy = 719`) at `+8,208 ± 4,920` (`z_g = +2.74`).
   - Even **in-sample**, the `N=69` GP mean never goes below `dy_pred = 4,683` (`max logl = -1.17` at `T = 2000`)! The GP is smoothing out the entire inner basin by `~4,700` in $\Delta\chi^2$.

#### 1.2 Minor/Moderate Code Bugs in `active_gp_inference.py`
- **`_compute_analytic_loo` (lines 374, 401, 414):** Uses `np.std(g)` (`ddof=0`) whereas BoTorch `Standardize(m=1)` uses `ddof=1` (`~0.8%` mismatch), AND computes `alpha = Ky_inv @ g_std_vec` assuming zero prior mean, ignoring `SingleTaskGP`'s learned `ConstantMean()`!
- **Convergence gate `or` bug (line 1332):** `epi_ok = (epi_to_temp_ratio <= 0.40) or (epi_to_noise_ratio <= 0.40)`. Using `or` allows stopping when `epi/T <= 0.40` even if `noise` collapsed to `35` (`epi/noise = 23`!), or conversely when `noise` is inflated.
- **Epistemic cloud `replace=False` with non-uniform weights (line 684):** Drawing `n_cloud = 512` out of `N ~ 1,250` (`41%`) *without replacement* using `p = w` distorts inclusion probabilities away from `w`. Verified numerically on `N=69`: because `pocoMC` ESS is high (`87–89%`), the resulting median `M_BH` shift is currently small (`8.46k → 8.61k`, `25.16k → 25.07k`), but it would fail badly if ESS ever drops.
- **`--dry-run` `inference_summary.json` omits `logZ_abs` (line 1448):** Writes only `y_min`-dependent `logZ`, so `N=64` (`-5.49`, `y_min = 559,672`) and `N=69` (`-6.69`, `y_min = 554,663`) cannot be compared directly (`-5,009 / 4,000 = -1.25` offset).

#### 1.3 Is Tempering `T = 2000` Mathematically Defensible?
Exact kinematic constraint census from `dataset_coords_diag.json` + `gaia_aniso_results.json` (`007_001`):

| Dataset | Apertures | Velocity bins | $N_{\rm obs}$ rows | $\chi^2$ (`007_001`) | $\chi^2 / N_{\rm obs}$ | Share of $\chi^2_{\rm kin}$ |
|---|---:|---:|---:|---:|---:|---:|
| HST PM | 1,406 | 23×23 = 529 | 743,774 | 488,927 | 0.657 | **88.1%** |
| Gaia DR4 PM | 69 | 27×27 = 729 | 50,301 | 59,355 | 1.180 | **10.7%** |
| MUSE LOSVD | 166 | 21 | 3,486 | 4,079 | 1.170 | 0.74% |
| LVM GH | 107 | 2 (`dsigma=100`) | 214 (107 active) | 1,729 | 8.08 (16.2 active) | 0.31% |
| Gaia DR4 RVS | 18 | 19 | 342 | 1,559 | 4.558 | 0.28% |
| **Total** | **1,766** | — | **~798,117** | **554,663** | **0.695** | **100%** |

- **Benchmarking `T = 2000`:**
  - $\chi^2_{\rm red} = 0.695$ (does NOT justify `T = 2000`).
  - Effective pixel correlation in 23×23 HST PM `veldist` histograms (~529 pixels driven by ~6–15 smooth modes / ~100–300 stars per bin) motivates $f_{\rm corr} \sim 35\text{–}90$, NOT 2000.
  - **van den Bosch & van de Ven (2009) heuristic** $\Delta\chi^2_{1\sigma} = \sqrt{2 N_{\rm obs}} = \mathbf{1,263.4}$, and orbit-library MC noise is $\sigma_{\rm MC} \sim 880\text{–}1,300$. Thus `T = 2000` is `~1.6×` the standard vdB09 heuristic — **pragmatically defensible as a conservative MC-noise-dominated tempering**, NOT a first-principles covariance calibration.
- **Two severe consequences of uniform `T = 2000`:**
  1. **All 3 LOS datasets are effectively erased from the posterior:** Combined MUSE + LVM + RVS contribute only `1.33%` of `chi2_kin` (`7,367`). Even a `17σ` improvement in LVM rotation (`Δchi2 = 300`) changes `logL` by only `300 / 4000 = 0.075`!
  2. **Strong `T`-sensitivity of credible intervals** (exact IS reweighting of saved `N=69` posteriors):
     - `goold26_nw`: `T=4000`: `28.5k [19.5k, 50.6k]` | `T=2000`: `25.2k [18.0k, 40.1k]` | `T=1000`: `22.2k [16.9k, 31.4k]` | `T=500`: `19.2k [16.7k, 25.2k]`.
     - `kin_only`: `T=2000`: `8.5k [4.7k, 17.7k]` (with `18.2%` of posterior mass piled at `3.16k–5.0k` and `60.5%` below `10k`, flat `max_logl = -1.33 to -1.17` across `3.2k–12k`!). **Bulk kinematics alone do NOT detect an IMBH; they only place an upper limit.**

#### 1.4 `EscapeFeasibility` Mode & Consistency Audit
- **No double-counting locally:** `grid_config_dr4std_pooled.yaml:191` sets `vesc` `Chi2Ext` `weight: 0.0` (must verify `chi2_ext_added == 0` in remote `all_models.ecsv`).
- **Discrepancy between documentation and actual saved runs:** `plot_goold26_synthesis.py:8` claims `using exact 1D-quadrature escape.log_p_bound`, yet **ALL saved runs** (`dr4grid_posterior_N64/vesc_on_T2000`, `goold26_posterior_N69/goold26_nw`, `goold26_avdm10`) ran with **`"escape_mode": "hard"`** — a **binary step function** accepting any model with $P_{\rm bound} \ge \Phi(-2) = 0.02275$ at **zero penalty** and rejecting $P_{\rm bound} < 0.02275$ with `logL = -inf`!
- **Impact of hard cliff vs soft Bayesian `log P_bound`:** Reweighting `N=69 kin_only` (2D `z=0`, NW, 10 Goold+26 stars, linearized error):
  - Hard `2σ` cliff (`P >= 0.02275`): `M_BH = 19.07k [13.72k, 34.24k]`
  - Soft Bayesian `log P_bound` (untempered `T_esc = 1`, mathematically consistent with independent fast stars): **`M_BH = 23.90k [17.54k, 38.63k]`** (`+25%` higher median, `+28%` higher 16th percentile!).
  - Soft + Milky Way tidal truncation ($r_t = 2800''$): **`M_BH = 25.87k [18.42k, 39.50k]`** (`+36%` higher median!).
- **`pocoMC` prior-volume / `logZ` semantics:** Returning `-inf` in `log_like_vec` for triaxial-invalid or `escape_mode="hard"` points multiplies `Z` by the surviving prior-volume fraction (`ΔlogZ = -0.90` for `goold26_nw` -> `41%` of `kin_only` survives; `ΔlogZ = -2.82` for `goold26_avdm10` -> only `6%` survives).

---

### Pillar 2: Goold+26 Fast-Star Table & the `71–74 km/s` vs `62 km/s` Discrepancy
**Primary files audited:** `2612.17784.txt`, `fast_stars_goold26.ecsv`, `audit_iter6/mge_mass_model.json`, `dynamite_analysis/escape.py`, `escape_chi2.py`.

#### 2.1 Star-by-Star Audit (`fast_stars_goold26.ecsv` vs Goold+26 Table 1)
- All 10 NIRSpec stars (`A–E, H–L`) match Goold+26 Table 1 identically: `dx_arcsec` (with $\cos\delta$) and `dy_arcsec` from AvdM10 `(201.696833, -47.479569)` agree to `<0.0001"`; `vlos = RV_NIRSpec - 232.99` and `vlos_err` match to `0.00 km/s`; `hypot(v2d, vlos)` matches Table 1 `v3D` to `0.000–0.016 km/s`.
- Goold+26 NW offset `(201.696680, -47.479456)` equals `(-0.3723, +0.4068)"` (caption: `(-0.372, +0.408)"`).
- Reproducing Goold+26 Eq. (5) at `D = 5.43 kpc`, `v_esc,cl = 62 km/s` gives **`M_BH,min = 16,578 Msun`** (paper: `1.66 × 10^4 Msun`, driven by K `16.6k` & A `16.5k`) at NW and **`34,747 Msun`** (driven by C `34.7k` & K `24.9k`) at AvdM10.
- **Distance inconsistency:** `fast_stars_goold26.ecsv` stores `v2d` at `5.43 kpc`, while `dr4grid` runs at `5.494 kpc` (`+1.18%`). Failing to rescale `v2d` by `5.494/5.43` understates `M_BH,min` by `~324 Msun` (`~2%`) at NW (`16,773` vs `17,097 Msun` at `v_cl = 62`).

#### 2.2 Exact 4-Part Physics Decomposition of `74.4 km/s` vs `62.0 km/s`
Evaluated directly on the exact DR4 MGE (`mge_mass_model.json`, `D = 5.494 kpc`, `007_001` parameters `Upsilon_r = 2.9149`, `q = 0.4723`, `fM_sBH = 1.961`, `fr_sBH = 0.721`):

| Potential Model | $\psi(0)\ [(\text{km/s})^2]$ | $v_{\rm esc}(0)\ [\text{km/s}]$ | $\Delta v_{\rm esc}$ vs previous |
|---|---:|---:|---:|
| 1. Sphericalized DR4 stars only, $\Phi(\infty)=0$ ($M_\star = 3.813\times 10^6 M_\odot$) | 1,956.5 | **62.55** | — |
| 2. + Oblate/triaxial deprojection (`q = 0.4723`, $i \approx 51^\circ$) | 2,167.4 | **65.84** | **`+3.29 km/s`** |
| 3. + Fiducial sBH (`fM=1, fr=1`, $46.8{\rm k}\ M_\odot$) | 2,389.0 | **69.12** | `+3.28 km/s` |
| 3b. + `007_001` sBH (`fM=1.96, fr=0.72`, $91.7{\rm k}\ M_\odot$) | 2,770.3 | **74.44** | **`+8.60 km/s`** (over #2) |
| **Effect of Milky Way tidal truncation at $r_t = 2800''$ (`74.6 pc`)**: $\sqrt{2\Phi(r_t)} = \mathbf{20.96\text{ km/s}}$ ($\psi(r_t) = 219.6\ (\text{km/s})^2$) | | | |
| 2 − $\Phi(r_t)$: Deprojected DR4 stars, **tidal-truncated** | 1,947.8 | **62.41** | **`−3.43 km/s`** (matches Goold+26 `62.0`!) |
| 2 − $\Phi(r_t)$ scaled to Baumgardt $3.55\times 10^6 M_\odot$ (`0.931×`) | 1,813.6 | **60.23** | `−2.18 km/s` |
| 3b − $\Phi(r_t)$: Deprojected DR4 stars + `007_001` sBH, **tidal-truncated** | 2,545.4 | **71.35** | **`−3.09 km/s`** |

**Key scientific implications:**
1. **`escape.py` explicitly uses $\Phi(\infty) = 0$ (lines 28–30), omitting Milky Way tidal truncation (`-219.6 (km/s)^2`, `-3.1 to -3.4 km/s` on $v_{\rm esc}(0)$).** Once you subtract $\Phi(r_t = 2800'')$, our deprojected DR4 stars-only escape speed drops from `65.84` to **`62.41 km/s` — matching Baumgardt/Goold+26's `62.0 km/s` to within `0.4 km/s`!**
2. **69% of the `+12.4 km/s` excess (`74.4` vs `62.0`) comes from `007_001`'s concentrated `92k Msun` sBH subcluster (`+603 (km/s)^2` = `+8.60 km/s`)!**
3. **Consequence for the fast stars:** At `v_esc,cl = 74.4 km/s`, **8 of the 12 fast stars (B, E, F, G, H, I, J, L, with `v = 62.9–70.8 km/s`) are ALREADY BOUND WITHOUT ANY IMBH**! Only **4 stars (A, C, D, K)** exceed `74.4 km/s`, and `M_BH,min(NW)` drops from `16.6k` (at `62 km/s`) to `14.2k` (`-14.5%`).
4. **2D projected $R$ (`z = 0`) vs 3D LOS-marginalized $r$ bias (isotropic $\sigma_z = 0.946''$):**
   - At `v_cl = 62.0 km/s`: 2D (`z=0`) `2σ` floor = **`14.1k`** vs 3D LOS-marginalized = **`19.5k`** (`P >= 0.023`) / **`26.1k`** (`ΔlogP = -2`).
   - At `v_cl = 74.2 km/s`: 2D (`z=0`) `2σ` floor = **`11.7k`** vs 3D LOS-marginalized = **`15.7k`** (`P >= 0.023`) / **`21.5k`** (`ΔlogP = -2`).
   - Evaluating $v_{\rm esc}$ at 2D $R$ (`z = 0`) systematically biases `M_BH` lower limits **LOW by `34–40%`**!

---

### Pillar 3: Gaia DR4 Outer Anisotropy, `R = 200–550"` Overshoot, & Data Prep
**Primary files audited:** `gaia_anisotropy_feasibility.py`, `gaia_aniso_results.json`, `audit_iter6_deep_observables.py`, `plot_2d_kinematic_maps.py`, `audit_iter6/part2_deep_audit.json`, `dynamite_frame.py`, `gaia_dr4/analysis/*`, `veldist/src/veldist/calibration2d.py`.

#### 3.1 Three Verified Bugs in Diagnostic Scripts (DYNAMITE Fit Itself Is Unaffected)
1. **Bug 3A — Confirmed `14.3°` PA-frame misalignment in `gaia_anisotropy_feasibility.py` (lines 48–71, 217–253):**
   - In DYNAMITE's x-East datapack (`dynamite_frame.py:339-372`), `(xbin, ybin)` are **unrotated (East, North)** sky positions, while `(vx, vy)` in `PM_2dhist` are **rotated by `angle_deg = +14.3°` (`PA_KIN = 104.3°`)** onto the major/minor axes (`pm1, pm2`).
   - `gaia_anisotropy_feasibility.py` projects `(vx, vy)` directly onto unrotated `(xbin, ybin)` without rotating `(xbin, ybin)` by `+14.3°`.
   - **Numerical proof on `v4pack` `hst_pm` & `gaia_pm`:**
     - At `rot = 0°` (bug): HST `150–320"` has fake radial expansion **`med(vR) = +1.65 km/s`** (`|vR/vT| = 0.242 = tan(13.6°)`), `vT = -6.56`, `sigT/sigR = 0.900`. Gaia `350–700"` has **`med(vR) = +1.50 km/s`**, `sigT/sigR = 0.907`.
     - At `rot = +14.3°` (fix): HST `med(vR)` collapses **80× to `-0.02 km/s`**, `vT = -6.76` (`+3.1%`), `sigT/sigR = 0.886`. Gaia `med(vR)` collapses to **`0.00 km/s`**, `vT = -5.57` (`+5.9%`), `sigT/sigR = 0.883`.
   - Because the bug was applied identically to data and model, the **anisotropy amplitude `|sigT/sigR - 1|` was attenuated by `12.2%`** (`2 sin²(14.3°)`) for both, leaving the qualitative mismatch intact (in fact, real outer Gaia tangential anisotropy is slightly *stronger* than plotted!).
2. **Bug 3B — Interlaced-tube orbit-index slicing bug (`gaia_anisotropy_feasibility.py:353-355`, `audit_iter6_deep_observables.py:232-237`):**
   - Verified in `dynamite/orblib.py:2532-2535, 2898-2900`: DYNAMITE's `combine_and_mirror_orblibs` stores the `30,000` tube orbits **interlaced** (`even = +L`, `odd = -L`) and ordered by energy (`iE = 0..29`).
   - Slicing `0:15000` as `tube_pos` and `15000:30000` as `tube_neg` actually splits **inner 15 energy shells vs outer 15 energy shells** — which is why `gaia_aniso_results.json` reported `tube_pos: n_active = 0` at `R > 900"` and `part2_deep_audit.json` reported `tube_pos = 0.02%` of total cluster mass!
3. **Bug 3C — Projected-mass $\chi^2$ included inside `kinchi2` (`gaia_anisotropy_feasibility.py:268-271`, `audit_iter6_deep_observables.py:213-216`):**
   - `gp.chi2_by_tag` lumps projected-mass $\chi^2$ (`pm_chi2 = 544–1,010`) into `set0/..set4/`. Both scripts report `recomp_kin = table_kin + pm_chi2` (e.g., `007_001`: `555,648.3` vs table `554,663.0`, `+985.3`), while `chi2_total` matches `all_models.ecsv` to `0.000`.

#### 3.2 Data Prep & Physical Origin of the `R = 200–700"` Overshoot
- **Data prep verified consistent:** `CLUSTER_DISTANCE_PC = 5494.0` (`veldist.calibration2d`) is used uniformly across HST PM, Gaia DR4 PM, MUSE, LVM, and RVS. `LVM` has `dsigma = 100 km/s` everywhere (deliberately de-weighted in $\sigma$, only `v` active with `dv = 0.43–1.51 km/s`). MUSE/RVS histogram `sig_d` matches table `sig_tbl` to `<0.09 km/s`.
- **Gaia DR4 `veldist` vs raw `profile_dr4_pm.ecsv` match:** Raw star-by-star Gaussian fits (`480–600"`: `sigR=12.19, sigT=10.34`; `1080–1320"`: `7.59, 7.94`, ratio `1.047`; `1620–1980"`: `5.70, 6.62`, ratio `1.161`) agree cleanly with `gaia_aniso_results.json` (`350–700"`: `11.61, 10.23`; `1100–1500"`: `7.28, 7.74`, ratio `1.053`; `1500–2100"`: `5.81, 6.41`, ratio `1.119`).
- **5-dataset overlap confirms a real physical radial-$M/L$ / equipartition mismatch:** Across `R = 150–700"`, constant-`ml=2.95` `Turbo#1` overshoots **all four** outer/LOS datasets simultaneously — MUSE (`+7.4%` at `150–250"`, `+9.5%` at `250–350"`), LVM (`+6.7%` at `250–350"`), Gaia PM (`+12.6%` at `350–550"`, `+8.1%` at `550–900"`), and Gaia RVS (`+8.1%` at `550–900"`) — and overshoots Gaia `sigR` by **`+10–15%`** out to `2100"` even in `007_001_gaia_only` (`12.87` vs `11.61`, `10.16` vs `8.99`, `7.95` vs `7.28`, `6.67` vs `5.81 km/s`). Because `HST PM` (`88.1%` of `chi2_kin`) pins constant `Upsilon_r ≈ 2.91` inside `R < 300"`, a constant-$M/L$ potential has `~15–25%` too much mass in the outskirts (and/or HST faint MS stars have higher dispersion than Gaia/MUSE RGB stars via partial equipartition!).

---

### Pillar 4: Counterfactual Script & Kamann Logistic $M/L(r)$ Math
**Primary files audited:** `run_counterfactual_batch.py`, `diff_cf01_vs_701.py`, `kamann_ml/kamann_logistic_ml.py`, `kamann_ml/run_kamann_ml_proto.py`, `dynamite/orblib.py`, `dynamite/physical_system.py`, `dynamite/weight_solvers.py`.

#### 4.1 `run_counterfactual_batch.py` Audit
- **Parameter units & config diff:** `BASE_701` stores linear physical values (`m-bh = 100.0`, `mscale-sbh = 1.961`, `rscale-sbh = 0.721`, `f-dh = 1e-6`), matching DYNAMITE's `all_models.ecsv` convention (`escape.py:115`). `config_cf.yaml` modifies only bounds (`bh.m` `[1.5, 5.5]`, `sbh.mscale` `[-0.5, 0.6]`), pops `escape_feasibility` (unused by `PooledModelIterator`), sets `output_directory`, and sets `total_cores = 32` (`orblib_box_chunks`/`orblib_tube_chunks` and `random_seed` unchanged).
- **`D = 5.25 kpc` PM rescaling (`cf07`, `cf08`):** Verified `PM_2dhist` bin sums are `0.97–0.99` (dimensionless probability per cell), so scaling `vxrange, vyrange` by `5.25 / 5.494` is exact for PM kinematics. Minor side-effect: `mge_sbh_cmc5e3.ecsv` (`Msun/pc^2`, arcsec `sigma`) implicitly scales $M_{\rm sBH} \propto D^2$ (`-8.7%`).
- **Verdict on `cf01_mbh_100` (`Δkinchi2 = −5,480`):** **NO local script bug explains it.** Two physically plausible hypotheses remain to be resolved immediately from remote `diff_cf01_vs_701.json`: (A) core `R < 30"` HST PM prefers cored `92k` sBH without an extra `12.3k` point mass; (B) chaotic scattering of zero-$L$ plunging box orbits by the `12.3k` Plummer cusp (`r_infl ~ 4.1"` vs `r_min = 0.316"`, whereas at `100 Msun` `r_infl = 0.034"`).

#### 4.2 Kamann Logistic $M/L(r)$ & DYNAMITE `mge_pot != mge_lum` Audit
- **DYNAMITE semantics verified sound:** `dyn_edit/orblib.py:628-667` scales `sbh_pot` via `sbh.scaled_mge(self.parset)` and divides `sbh_pot.data['I'] / self.parset['ml']` (so Fortran's global `ml` multiplication scales `stars.mge_pot` while keeping `StellarBlackHolesMGE` strictly physical!), writes `stars.mge_pot + sbh_pot` to `parameters_pot.in` and `stars.mge_lum` to `parameters_lum.in`; `weight_solvers.py:1498-1505` reads `intrinsic_masses` and `projected_masses` strictly from `stars.mge_lum`.
- **Numerical accuracy on actual DR4 MGE (`audit_pillar4_kamann.py`):**
  - `build_logistic_mge_table` produces strictly positive weights (`w_j >= 1.00`, zero dropped Gaussians) across all 3 prototypes (`kam01_mild`, `kam02_strong`, `kam03_wide`), matching target spherical 3D $\Upsilon(r)$ to **`0.25–0.69%`** and spherical $M(<r)$ to **`<1.7%`** (`<0.6%` at `r >= 100"`), lowering $M_\star$ from `3.813e6` to **`3.315–3.478 × 10^6 Msun`** (matching Baumgardt's `3.55e6 Msun`!).
- **Bug 4A (Confirmed):** `effective_ml_profile_3d` (`kamann_logistic_ml.py:109`) AND the staged v4 blueprint `scaled_mge_pot` (`line 132`) call `logistic_gaussian_weights(...)` **WITHOUT `L_weights`**, silently reverting to naive `w(sigma_j)` weighting with **`4.9–8.6%` error** (e.g., `2.638` vs true `2.440` at `r = 500"` in `kam02_strong`)!
- **Physics Pitfall 4B (Oblate/Triaxial Potential Flattening):** In the DR4 MGE, Gaussian G09 (`sig = 192.1"`, `13.5%` of light) is much flatter (`q_obs = 0.766` → `q_intr = 0.472` at `q_stars = 0.4723`) than neighboring G08 (`q_intr = 0.902`) and G10 (`q_intr = 0.760`). Upweighting G09 by `w_09 = 1.42–1.50` while keeping G10 at `1.05–1.10` creates an **`11–13%` pole-to-equator $M/L$ anisotropy** at `r = 200–350"` (`kam02_strong` at `r = 300"`: minor axis `2.384` [`-9.0%`], major axis `2.683` [`+2.4%`], target `2.619`).

---

### Pillar 5: Saved `dynamite-turbo` Benchmark & Roadmap Evidence
**Primary files audited:** `turbo_v4/TIER1_TIER3_V4_ROADMAP.md`, `turbo_v4/results/*.json`, `turbo_v4/v4_patches/*`, `turbo_v4/bench_tier1a_zerocopy.py`, `bench_tier1b_e2e_dprkn8.py`, `audit_iter6/part1_table_audit.json`, `scratch/build_v13_champion.py`.

#### What Was Genuinely Verified vs Extrapolated
- **Genuinely verified on real ω Cen data:**
  1. `int_dsyrk` sparse C-contiguous tuning (`tier1a_results.json`): `sp_thresh = 4000` cuts `int_dsyrk` to `38.7 s`, bit-exact (`Δkinchi2 = 0.000000`, `1,040.8 s` total vs `1,158.8 s` regression at `sp_thresh = 6500`).
  2. `DPRKN8` 3-family `dithering=3` ablation (`tier1b_v2_results.json`, `16,200` dithers): `661.7 s → 382.3 s` (`1.73×` CPU for `pi`), `2.886B → 1.408B` `nfcn`, `891 → 0` retries.
  3. `DPRKN8_v2_hoist` E2E 45k-orbit run (`e2e_dprkn8_summary.json`): `1,944.5 s → 1,145.1 s` CPU (`1.70×`), `6.050B → 2.327B` `nfcn` (`2.60×`), `14,638 → 0` retries, `Δkinchi2 = +265.3` (below `474.4` seed jitter). **Caveats:** run ONLY at **`dithering=1`** (`kinchi2 = 639k`), had **`Δchi2_tot = +7,079.5`** (edge mass-cell noise), and tested **`hoist` (no PI)** whereas `v4_patches/dprkn_integrators.f90` contains **PI (`beta = 0.04`)**!
  4. Tier 3B `eim`-floor (`tier3b_eim_summary.json`): `floor_rel = 1e-4` cuts seed jitter `474.4 → 121.0` (`3.92×`), improves core mass fidelity by `44%`, lowers `kinchi2` by `-13,766`, at `~3×` slower ADMM (`376 s → 1,041 s`).
- **Extrapolated / NOT YET verified end-to-end:**
  1. Tier 1A zero-copy PM packer (`pack_strided_pm_tiled.c`, `36.16×`, `-335 s/solve`, `-11.4 GiB`): measured ONLY in a **synthetic standalone microbenchmark** (`bench_tier1a_zerocopy.py`, `n_v = 484` instead of actual HST `529`), never wired into `weight_solvers.py` or verified on a real solve. (Note: `v4_patches/pack_strided_pm_tiled.c` cleanly fixed the `__builtin_alloca` stack concern from the benchmark script, though it does not compute `rnnz` — check whether `weight_solvers.py` needs `rnnz`!)
  2. Full `dynamite-turbo v4` throughput table (`7.0–7.5 CPU-h/model`, `~1.35–1.50 h` / 12-model round) is a **projection** combining synthetic Tier 1A + `dithering=1` `DPRKN8`.
  3. `DPRKN8` has never been tested at `dithering=3` E2E, at `M_BH = 50k–100k Msun`, or on a rotating potential (`Omega != 0` fallback).
- **Anomaly flagged in `part1_table_audit.json` (`Turbo v3` `iter6` vs `Legacy` `iter 0..5`):** `iter6` models log **`1.07–2.37 BILLION` `rmin_hits`** and `13k–44k` retries vs Legacy's `0` `rmin_hits` and `396k–737k` retries. Local `build_v13_champion.py` explains this via `count_Rmin` instrumentation inside `rmin = 0.00316"` (harmonic MGE core + exact analytic Plummer BH), **but we MUST verify on the node that production `$W/dynamite-turbo`'s `interpolpot.f90` matches this exact code and passes a direct same-parameter `Turbo v3` vs `Legacy` parity check!**

---

## Exact Remote Verification Checklist (Once MPCDF SSH Is Restored)

1. **`cf01_mbh_100` (`−5,480`) forensic resolution:**
   - Read `$W/dr4std/counterfactuals/counterfactual_summary.json` (all 8 counterfactuals `cf01..cf08`) and `$W/dr4std/diag_cf01_vs_701/diff_cf01_vs_701.json`.
   - Diff `$W/dr4std/grid/config_turbo_v3.yaml` vs `$W/dr4std/counterfactuals/batch_d5494/config_cf.yaml` AND vs `$W/dr4std/grid/config.yaml` (Legacy).
   - Check `cf01..cf04` monotonicity (`M_BH = 100, 3162, 5500, 12287, 30000`) and radial HST PM $\Delta\chi^2$ rings (`R < 15"` vs `50–320"`) + box-orbit weight fractions!
2. **Active-GP live state & noise-collapse audit:**
   - Inspect latest `$W/dr4std/inference/` `convergence_history.json`, `loo_diagnostics.json`, `verification_report.json` (if Phase 4 ran), and `all_models.ecsv` (`N` models, `chi2_ext_added == 0` for all rows, check if `inferred_noise_chi2_at_1k` collapsed to `~35` in later rounds!).
   - Inspect `$W/dynamite_analysis/escape_feasibility.py` (or wherever `dynamite_analysis.escape_feasibility` lives on the node) to verify its exact `v_esc` formula, `z = 0` vs `z`-marginalization, `v2d` distance scaling, and `log_p_propose` threshold.
3. **Kamann logistic $M/L(r)$ prototype results:**
   - Read `$W/dr4std/kamann_proto/kamann_proto_results.json` (`kam01..kam03`, `w1` and `w10`): verify whether lowering outer $M/L(r)$ actually breaks the `Gaia sigR` `+10–15%` overshoot and raises outer `sigT/sigR` toward `1.05–1.12` (re-evaluated with the `+14.3°` PA rotation fix!).
4. **`dynamite-turbo v3` numerical integrity:**
   - Inspect `$W/dynamite-turbo/legacy_fortran/interpolpot.f90` (`rmin2` definition, `bh_accel` placement, `ip_testaccuracy` log output on `006_007` / `007_001`).
   - Verify whether a direct **same-parset** `Turbo v3` vs `Legacy` integration+NNLS parity benchmark exists (and what `|Δkinchi2|` and `|Δchi2_mass|` were measured at `dithering=3`!).
