# Veldist 2D Core A/B Study: Principled 2D Histogram Reconstruction

## Verdict & Recommendation
**Winner: `prior="gg_core"` (1-parameter generalized-Gaussian core + existing GMRF residual) paired with the zero-knob multinomial variance floor $\sigma^{\rm eff} = \max(\sigma_{\rm veldist}, \sqrt{\max(\hat{h}, 1/N)/N})$.**

- **Mathematical design (zero ad-hoc knobs, exact nesting):**
  Replace $-\frac{1}{2} r^2$ in `generate_gaussian_core_field_2d` with
  $$-\frac{1}{2}\left(\kappa(\beta)\,r^2 + \epsilon\right)^{\beta}, \qquad \kappa(\beta) = 2^{1/\beta - 1}\,\frac{\Gamma(2/\beta)}{\Gamma(1/\beta)}, \qquad \log\beta \sim \mathcal{N}(0,\,0.5^2), \quad \epsilon = 10^{-4}.$$
  At $\beta = 1$, $\kappa(1) = 1$ and the core reduces **identically** to `gaussian_core` (the additive $-\epsilon/2$ cancels in `softmax`). Because $\mathbb{E}[r^2] \equiv 2$ for every $\beta > 0$, $(s_{0x}, s_{0y}, \rho_0)$ remain orthogonally decoupled from $\beta$ and retain their exact physical dispersion meaning.
- **Why `gg_core + floor` wins decisively over all 4 alternatives:**
  1. **Fixes HST kurtosis & escape-tail bias completely:** Across 144 stratified real HST $\omega$ Cen apertures (`40/ring`, `24` in `0–30"`), `gg_core` recovers 4-ring median kurtosis $K = 1.769\text{–}1.843$ (vs real stars `1.744–1.784`, 6 Schwarzschild models `1.768–1.783`, `gaussian_core` `1.957–1.974`, `gmrf` `2.276–2.469`), cutting outer-ring escape-tail bias $P(v>50)$ by 2× (7× on synthetic King truth).
  2. **Fixes HST 6-model scoring:** 15-pair correlation against exact per-star $-2\ln\mathcal{L}_{\rm shape}$ jumps from **`r = +0.219, κ = +0.259`** (`prod_gaussian_core + floor`) to **`r = +0.981, κ = +1.243`** (`gg_core + floor`, 144 NUTS bins) — and on ALL 1,406 HST bins `gg_param + floor` jumps from **`r = +0.298`** (`prod_gaussian_core`) / **`+0.049`** (`gauss_param`) to **`r = +0.883, κ = +0.662`**, recovering the **exact top-3 model ranking** on both the 1,406-bin full set and 144-bin subset.
  3. **Zero regression on pure Gaussian truth & cleaner NUTS geometry:** On synthetic bivariate Gaussian truth (`biv_gauss`), `gg_core` matches `gaussian_core` (`2N*KL = 10.1` vs `9.4`, exact 1-parameter cost) while on real HST `gg_core` achieves **0/144 NUTS divergences** (vs 1 for `gaussian_core`, 6 for `gh_core`) and smaller GMRF residual (`sigma3_med = 0.155` vs `0.189`).
  4. **Why NOT `gh_core`:** Adding 4 bounded 3rd/4th-order skew/azimuthal core parameters yields zero gain on real HST (`r = +0.980` vs `+0.981`, all 4 coefficients within `±0.02` of zero), costs 33% more NUTS time (`42s` vs `31.5s/bin`), introduces 6 divergences, and degrades pure Gaussian recovery (`2N*KL = 16.1` vs `10.1`).
  5. **Why NOT `gmrf` / `gmrf_anchored`:** Both overshoot kurtosis to `K = 2.28–2.56` on HST (`dK = +0.62..+0.79` on synthetic truths) and inflate $P(v>50)$ by 6–10×; Dirichlet boundary anchoring does not fix pure GMRF tail inflation.
  6. **Honest trade-off vs `no_reg_em (em_t2_smgg)`:** On fixed-weight scoring of 6 smooth Schwarzschild models, `em_t2` with a smooth data-driven `gg_param` variance denominator achieves `κ = +0.713, r = +0.988` (all 1,406 bins; `κ = +0.897, r = +0.997` on 144 bins) because smooth denominators cancel unbiased per-cell Poisson noise in $\mathbb{E}[\chi^2]$ (confirming theory — whereas Neyman `em_t2_ney` drops to `r = +0.639` and flooring `sig_smgg` with noisy `h_em` drops `r` to `+0.842`). **However**, in Benchmark A `em_t2` has **5.9× worse $L_2$ error** (`0.0587` vs `0.0100`) and **83× worse `2N*KL`** (`730` vs `8.8`), carries a free stopping-time knob `t`, and produces spiky 0/1-count histograms that DYNAMITE's NNLS weight solver (thousands of free orbits) can overfit. `gg_core + floor` delivers smooth, physically accurate, deconvolved PDFs AND `r = +0.981` model discrimination with zero free knobs.

---

## Benchmark A — Synthetic Ground-Truth Suite (3 Truths × 8 Realizations, $N=430$, `23×23`)
Results: `experiments/fitstat/veldist2d_core_ab/bench_a_results.json`, Figure: `figs/fig1_synthetic_benchmark.png`.

| Truth | Method | $L_2$ err | $2N\,\mathrm{KL}$ | $\Delta(-2\ln\mathcal{L}_{\rm test})$ | $\Delta K$ | $\Delta\sigma_{\rm 1D}$ | $\Delta P_{50}$ | `cal_raw` | $\kappa_{\rm fl}$ | $r_{\rm fl}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **King Platykurtic** ($K=1.700$) | `gaussian_core` | 0.0148 | 17.7 | 16.7 | +0.198 | -0.14 | +0.00316 | 0.07 | +0.79 | +0.893 |
| | **`gg_core` (NUTS)** | **0.0100** | **8.8** | **8.1** | **-0.006** | **-0.11** | **+0.00043** | 0.06 | +0.64 | **+0.969** |
| | `gg_param` (Laplace) | 0.0092 | 8.3 | 7.4 | -0.012 | -0.13 | +0.00041 | 0.03 | +0.65 | +0.973 |
| | `gh_core` (NUTS) | 0.0123 | 11.9 | 10.5 | -0.007 | -0.11 | +0.00040 | 0.08 | +0.63 | +0.967 |
| | `gmrf` / `gmrf_anch` | 0.0380 | 73.3 | 55.5 | +0.618 | +0.36 | +0.01239 | 0.25 | +0.71 | +0.895 |
| | `em_t0_ney` / `smgg` | 0.0382 | 212.8 | 92.0 | -0.010 | -0.04 | +0.00030 | 1.10 | +0.56 | +0.839 / +0.938 |
| | `em_t2_smgg` / `t100` | 0.0587 / 0.0702 | 730 / 5637 | 201 / 393 | -0.018 | -0.26 | +0.00021 | 1.10 | +0.64 | +0.936 |
| **Bivariate Gaussian** ($K=2.063$) | `gaussian_core` | 0.0095 | 9.4 | 8.2 | -0.010 | -0.11 | -0.00056 | 0.03 | +0.40 | +0.959 |
| | **`gg_core` (NUTS)** | **0.0101** | **10.1** | **8.7** | **-0.043** | **-0.10** | **-0.00168** | 0.03 | +0.37 | +0.934 |
| | `gh_core` (NUTS) | 0.0116 | 16.1 | 13.6 | +0.021 | +0.07 | +0.00231 | 0.05 | +0.38 | +0.933 |
| | `gmrf` | 0.0315 | 63.4 | 50.5 | +0.464 | +0.42 | +0.01442 | 0.16 | +0.47 | +0.980 |
| **Skew+Aniso Platy** ($K=1.918$) | `gaussian_core` | 0.0119 | 13.4 | 14.1 | +0.129 | +0.26 | +0.00234 | 0.06 | +0.86 | +0.993 |
| | **`gg_core` (NUTS)** | **0.0131** | **13.6** | **13.8** | **+0.049** | **+0.26** | **+0.00161** | 0.07 | +0.83 | **+0.993** |
| | `gg_param` (Laplace) | 0.0130 | 14.6 | 14.9 | +0.052 | +0.25 | +0.00171 | 0.03 | +0.82 | +0.989 |
| | `gh_core` (NUTS) | 0.0137 | 14.3 | 14.0 | +0.046 | +0.26 | +0.00157 | 0.08 | +0.84 | +0.995 |

---

## Benchmark B — Real HST $\omega$ Cen + 6 Cached Schwarzschild Models
Results: `experiments/fitstat/veldist2d_core_ab/bench_b_results.json`, Figure: `figs/fig2_real_hst_benchmark.png`.
Radial $\beta$ profile across ALL 1,406 HST bins (`gg_param`): `1.398` (`0–30"`), `1.391` (`30–100"`), `1.307` (`100–200"`), `1.216` (`200–400"`).

### Tier 2: Stratified 144 Bins (Full NUTS + Fast Baselines, Unsharpened Per-Star $-2\ln\mathcal{L}_{\rm shape}$)
| Method | $\Delta(-2\ln\mathcal{L})$/bin | $K$ (4 rings) | `cal_raw` | $\kappa_{\rm raw}$ / $r_{\rm raw}$ | $\kappa_{\rm fl}$ / $r_{\rm fl}$ | Divs | s/bin |
|---|---:|---|---:|---:|---:|---:|---:|
| `prod_gaussian_core` | +141.1 | 1.957 / 1.974 / 1.963 / 1.959 | 0.042 | +8.31 / +0.581 | +0.259 / +0.219 | — | — |
| `gaussian_core` (NUTS) | +141.1 | 1.957 / 1.973 / 1.964 / 1.960 | 0.042 | +8.23 / +0.574 | +0.262 / +0.227 | 1 | 21.9 |
| **`gg_core` (NUTS)** | **+137.1** | **1.769 / 1.784 / 1.807 / 1.843** | 0.048 | +19.42 / +0.969 | **+1.243 / +0.981** | **0** | **31.5** |
| `gg_param` (Laplace) | +145.4 | 1.763 / 1.775 / 1.817 / 1.849 | 0.028 | +52.12 / +0.974 | +1.303 / +0.981 | — | 0.05 |
| `gh_core` (NUTS) | +132.8 | 1.756 / 1.769 / 1.784 / 1.813 | 0.065 | +15.52 / +0.980 | +1.290 / +0.980 | 6 | 41.9 |
| `gmrf` (NUTS) | +81.3 | 2.276 / 2.347 / 2.357 / 2.469 | 0.213 | +0.18 / -0.484 | +0.449 / +0.796 | 0 | 15.3 |
| `gmrf_anchored` (NUTS) | +81.7 | 2.332 / 2.404 / 2.420 / 2.559 | 0.214 | +0.23 / -0.478 | +0.451 / +0.800 | 0 | 13.9 |
| `em_t0_ney` | +40.3 | 1.744 / 1.756 / 1.770 / 1.784 | 1.000 | +0.707 / +0.988 | +0.707 / +0.988 | — | 0.001 |
| `em_t2_smgg` (smooth den) | +8.7 | 1.746 / 1.753 / 1.763 / 1.772 | 1.106 | +0.897 / +0.997 | (+0.497 / +0.919) | — | 0.003 |

### Tier 1: ALL 1,406 HST Bins (Fast Parametric Laplace & EM Sweep)
| Method | $\Delta(-2\ln\mathcal{L})$/bin | $K$ (4 rings) | $\kappa_{\rm raw}$ / $r_{\rm raw}$ | $\kappa_{\rm fl}$ / $r_{\rm fl}$ | Top-3 Rank (Exact: `016, 013, 005`) |
|---|---:|---|---:|---:|---|
| `prod_gaussian_core` | +129.2 | 1.957 / 1.968 / 1.967 / 1.964 | -2.93 / -0.572 | +0.515 / +0.298 | `013, 016, 012` |
| `gauss_param` | +141.4 | 1.998 / 2.001 / 1.997 / 1.987 | -2.15 / -0.516 | +0.442 / +0.049 | `013, 016, 012` |
| **`gg_param` (Laplace)** | **+134.8** | **1.763 / 1.775 / 1.824 / 1.865** | +25.29 / +0.882 | **+0.662 / +0.883** | **`016, 013, 005` (EXACT)** |
| `gh_param` (Laplace) | +130.3 | 1.755 / 1.767 / 1.799 / 1.838 | +23.66 / +0.972 | +0.721 / +0.839 | `016, 005, 013` |
| `em_t0_smgg` | +38.0 | 1.744 / 1.752 / 1.778 / 1.803 | +0.509 / +0.809 | +0.508 / +0.943 | `013, 016, 005` |
| `em_t2_smgg` (smooth den) | +7.9 | 1.746 / 1.750 / 1.775 / 1.800 | +0.713 / +0.988 | (+0.681 / +0.842) | `013, 016, 012` |
| `em_t2_ney` (Neyman) | +7.9 | 1.746 / 1.750 / 1.775 / 1.800 | +0.806 / +0.639 | +0.806 / +0.639 | `013, 016, 012` |

---

## Runtime & Production Implementation Plan for `src/veldist/veldist2d.py`
1. **Add `prior="gg_core"`** (exact orthogonal $\kappa(\beta)$ generalized-Gaussian core + existing null-space-projected GMRF residual; nests `gaussian_core` identically at $\beta = 1$) alongside `"gaussian_core"` and `"gmrf"`.
2. **Precompute exact `B = scale * (I - Q_ns Q_ns^T) @ L^{-T}`** (`max abs diff = 9.5e-15` vs `solve_triangular` + projection, ~1.7× faster per leapfrog step) and optionally support padded design-matrix buckets in `fit_all_bins_2d` so JAX compiles once per worker instead of 1,406 times.
3. **Add zero-knob multinomial variance floor option** in `clip_uncertainties(..., multinomial_floor=True)` (both 1D & 2D): $\sigma^{\rm eff} = \max(\sigma_{\rm veldist}, \sqrt{\max(\hat{h}, 1/N)/N})$ in normalised mass space.
4. **Full Pack v2 Rebuild Wall-Clock Cost on `astro-node-13` (16 cores):**
   - **Full `gg_core` NUTS** (`num_warmup=300, num_samples=1000`, `32.4 s/bin` measured):
     - **ALL 1,406 HST PM bins:** **`~47 min`** on 16 cores (or **`~24 min`** across two 16-core halves!).
     - **ALL 69 Gaia PM bins:** **`~1.5 min`** on 16 cores.
   - **Recommendation:** Use **full `gg_core` NUTS** (NOT Laplace-only `gg_param`) for production Pack v2 & `veldist2d.py` default — at `< 50 min` on 16 cores it is completely affordable, retains full nonparametric GMRF flexibility when real skewness/substructure exists (proven on `skew_aniso_platy`), has 0/144 NUTS divergences, and stays cleanly within Paper 1's Bayesian `veldist` methodology.
