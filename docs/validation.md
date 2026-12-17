# Validation

This page summarises the statistical validation of the 1D (`KinematicSolver`)
and 2D (`KinematicSolver2D`) solvers: simulation-based calibration (SBC),
frequentist coverage on physically motivated mock truths, baseline comparisons,
runtime scaling, and the synthetic validation of the default `prior="gg_core"`
and `multinomial_floor=True` settings.

## Validation Methodology

### Simulation-Based Calibration (SBC)

Simulation-based calibration (Talts et al. 2018) tests internal consistency
between the model specification and the sampler. Parameters are drawn from the
prior, synthetic data are simulated from those parameters, the solver fits each
dataset, and the rank of each true parameter among its posterior draws is
recorded. When the model and sampler are implemented correctly, those ranks are
uniform. Implementation bugs such as a mis-scaled random walk, a half-bin grid
offset, or an unconditioned `numpyro.factor` term produce non-uniform ranks.
SBC verifies implementation correctness, not whether the prior matches real
astrophysical distributions.

### Frequentist Coverage

Coverage tests evaluate performance against fixed, physically motivated truths
that are not drawn from the prior. For each truth, many mock datasets are
simulated and fitted, and we measure how often the true quantity falls inside
the nominal 68% credible interval. Coverage matters directly for downstream
dynamical codes such as Dynamite, which treat the reported per-bin or per-cell
uncertainties as calibrated error bars.

### Metrics

Each diagnostic checks a different aspect of accuracy and has a specific
limitation:

| Metric | Question answered | Target | Caveat |
|---|---|---|---|
| SBC failure fraction | Share of simulations failing (NaN, crash, or low ESS) | $\le 2\%$ | Discrete count; at $n = 30$, a single failure is sampling noise. |
| SBC rank uniformity (KS $p$) | Are posterior ranks uniform? | $p > 0.05$ | Evaluated only on completed runs; always read alongside the failure rate. |
| ESS | Effective number of independent draws | $\gg 20$ | Measures mixing, not accuracy. |
| Moment coverage | Does the 68% CI contain the true moment? | $0.68$ | Over-wide error bars inflate coverage; read alongside efficiency. |
| **Per-bin / per-cell coverage** | Does `median +/- uncertainty` contain the true bin mass? | $0.68$ | Empty tail bins trivially over-cover ($\sim 0.88$) due to uncertainty floors and must be excluded. |
| Efficiency | Estimator scatter divided by Cramér-Rao optimum ($\sigma/\sqrt{N}$ for mean, $\sigma/\sqrt{2N}$ for $\sigma$) | $1.0$ | Values below $1.0$ indicate prior shrinkage, not super-efficiency; always check bias. |
| Bias | Systematic offset in the recovered value | $\approx 0$ | Interpret relative to the statistical precision, not in isolation. |

Three practical guidelines follow from these definitions:

1. **Efficiency below 1.0 indicates shrinkage, not superiority.** No unbiased
   estimator beats the Cramér-Rao bound, so efficiency under 1.0 must always be
   checked against bias.
2. **Per-bin coverage is stricter than moment coverage.** Collapsing $\sim 40$
   bins into a few moments can hide under-covered bins behind over-covered
   ones. For example, tightening `SIGMA3_RATE` from $1.0$ to $5.0$ left moment
   metrics unchanged while per-bin coverage on `skew_normal_h3` fell from
   $0.680$ to $0.609$.
3. **Shrinkage priors flatter zero-signal truths.** Symmetric truths
   (`flat_top_tangential`, `student_t_h4`) have zero true skewness, so a tight
   prior can achieve high skewness coverage trivially. Likewise, a pure
   Gaussian truth does not test the cost of a Gaussian core.

SBC serves as a pass/fail correctness gate. Among configurations that pass SBC,
defaults are chosen by per-bin coverage first and then by recovery of non-zero
moments.

---

## Generalized-Gaussian Core (`prior="gg_core"`) and Multinomial Floor

Both `KinematicSolver.run` and `KinematicSolver2D.run` default to
`prior="gg_core"`, which adds one orthogonal radial shape parameter $\beta$
($\log \beta \sim \mathcal{N}(0, 0.5^2)$) on top of the RW-3 / GMRF residual.
At $\beta = 1$, `gg_core` matches `gaussian_core` identically after `softmax`
(verified to $< 10^{-13}$ in `tests/test_gg_core_and_floor.py`). All 1D and 2D
batch and Dynamite export functions (`fit_all_bins`,
`write_dynamite_kinematics`, `fit_all_bins_2d`, `write_dynamite_kinematics_2d`)
default to `multinomial_floor=True` (with `multinomial_floor=False` available
for raw marginal uncertainties; raw `intrinsic_pdf` draws are never altered).

### 1D Synthetic Validation ($N = 150$, 21 bins, 6 realisations, 4 chains)

Evaluated across four 1D truths with per-star measurement errors of
$1.5\text{--}4.0\;\mathrm{km\,s^{-1}}$ at `target_accept_prob=0.95`:

| Truth ($K_{\mathrm{1D, true}}$) | Prior | $L_2$ error | $2N\,\mathrm{KL}$ | $\Delta K_{\mathrm{1D}}$ | $\Delta\sigma$ (km/s) | Median $\beta$ | Worst $\hat{R}$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Gaussian (`2.98`) | `gaussian_core` | 0.0179 | 1.39 | $-0.015$ | $-0.42$ | 1.00 | 1.003 |
| | `gg_core` | 0.0221 | 1.87 | $-0.051$ | $-0.37$ | 1.04 | 1.003 |
| Skew-normal (`3.27`) | `gaussian_core` | 0.0376 | 4.92 | $-0.079$ | $-0.64$ | 1.00 | 1.011 |
| | `gg_core` | 0.0383 | 5.57 | $-0.179$ | $-0.60$ | 1.24 | 1.007 |
| Platykurtic King (`2.35`) | `gaussian_core` | 0.0385 | 5.83 | $+0.418$ | $-0.55$ | 1.00 | 1.005 |
| | `gg_core` | **0.0344** | **4.56** | **$+0.191$** | $-0.53$ | 1.38 | 1.028 |
| Leptokurtic Student-$t$ (`4.35`) | `gaussian_core` | 0.0287 | 6.36 | $-0.677$ | $-0.84$ | 1.00 | 1.011 |
| | `gg_core` | **0.0281** | **4.75** | **$-0.494$** | $-0.74$ | 0.82 | 1.006 |

On platykurtic King and leptokurtic Student-$t$ distributions, `gg_core` lowers
$2N\,\mathrm{KL}$ by $22\text{--}25\%$ and cuts kurtosis bias by more than a
factor of 2 on the King profile (and $27\%$ on Student-$t$), while incurring
the expected $\sim 0.5$-nat one-parameter cost on pure Gaussian and skew-normal
truths.

### 2D Synthetic Validation ($N = 430$, $23 \times 23$ grid, 8 realisations)

Evaluated across three 2D truths with correlated proper-motion errors of
$0.5\text{--}2.0\;\mathrm{km\,s^{-1}}$. In the table below:

- `cal_raw` $= \mathrm{median}(N \sigma_{\mathrm{veldist}}^2 / h_{\mathrm{true}})$
  and `cal_fl` $= \mathrm{median}(N \sigma_{\mathrm{eff}}^2 / h_{\mathrm{true}})$
  measure per-cell variance calibration relative to the multinomial scale
  (target $\approx 1$) before and after applying `multinomial_floor=True`.
- $\kappa_{\mathrm{fl}}$ and $r_{\mathrm{fl}}$ are the slope and Pearson
  correlation of diagonal-$\chi^2$ differences (with the multinomial floor
  applied) against exact per-star $-2\ln\mathcal{L}$ differences across model
  perturbations.

| Truth ($K_{\mathrm{2D, true}}$) | Prior | $L_2$ error | $2N\,\mathrm{KL}$ | $\Delta K_{\mathrm{2D}}$ | $\Delta P(v > 50)$ | `cal_raw` | `cal_fl` | $\kappa_{\mathrm{fl}}$ / $r_{\mathrm{fl}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| King platykurtic (`1.700`) | `gaussian_core` | 0.0148 | 17.7 | $+0.198$ | $+0.00316$ | 0.07 | 1.09 | $+0.79$ / $+0.893$ |
| | `gg_core` | **0.0100** | **8.8** | **$-0.006$** | **$+0.00043$** | 0.06 | 1.10 | $+0.64$ / **$+0.969$** |
| | `gmrf` | 0.0380 | 73.3 | $+0.618$ | $+0.01239$ | 0.25 | 1.24 | $+0.71$ / $+0.895$ |
| Bivariate Gaussian (`2.063`) | `gaussian_core` | 0.0095 | 9.4 | $-0.010$ | $-0.00056$ | 0.03 | 1.12 | $+0.40$ / $+0.959$ |
| | `gg_core` | 0.0101 | 10.1 | $-0.043$ | $-0.00168$ | 0.03 | 1.12 | $+0.37$ / $+0.934$ |
| Skew + aniso. platykurtic (`1.918`) | `gaussian_core` | 0.0119 | 13.4 | $+0.129$ | $+0.00234$ | 0.06 | 1.11 | $+0.86$ / $+0.993$ |
| | `gg_core` | 0.0131 | 13.6 | **$+0.049$** | $+0.00161$ | 0.07 | 1.11 | $+0.83$ / **$+0.993$** |

On this 529-cell grid ($< 1$ star per cell), `gg_core` halves
$2N\,\mathrm{KL}$ ($17.7 \to 8.8$), removes the 2D kurtosis bias
($+0.198 \to -0.006$), and reduces excess probability beyond the escape
velocity ($v > 50\;\mathrm{km\,s^{-1}}$) by a factor of $7$, with minimal cost
on a pure bivariate Gaussian truth. Enabling `multinomial_floor=True` restores
per-cell variance calibration from `cal_raw = 0.03–0.07` (reflecting
$14\text{--}30\times$ smoothing shrinkage) to `cal_fl ≈ 1.1`, bringing
diagonal-$\chi^2$ slopes against the exact per-star log-likelihood from
$\kappa \sim 25\text{--}70$ down to $0.6\text{--}0.8$ with correlation
$r = 0.93\text{--}0.99$.

![Synthetic validation of gg_core and the multinomial variance floor](images/fig_gg_core_validation.png)

*Synthetic validation of the default settings (`prior="gg_core"`,
`multinomial_floor=True`): (a) live 1D platykurtic King recovery ($N = 200$)
comparing `gg_core` (median and 68% credible interval) against `gaussian_core`
and `rw1` on a log-density scale; (b) $2N\,\mathrm{KL}$ across the 1D and 2D
synthetic validation benchmarks above; (c) per-cell uncertainty versus
normalised cell mass for a live 2D synthetic fit ($N = 430$, $23 \times 23$
grid), contrasting raw smoothing-shrunk $\sigma_{\mathrm{veldist}}$ with the
parameter-free multinomial floor $\sigma_{\mathrm{eff}}$.*

---

## 1D Calibration Suite

The core calibration suite below was established for `prior="gaussian_core"`
(the $\beta = 1$ limit of `gg_core`) and `prior="rw1"` and governs the shared
RW-3 deviation scale (`SIGMA3_RATE = 0.35`), NUTS sampler settings, and
information-content recovery limits.

### SBC, Prior-Predictive Null Space, and Bias

- **SBC** (`tests/test_calibration.py`, `n_bins=15`, `n_stars=200`, 500 warmup
  + 1200 samples, `n_sims=30`): passes with zero failed simulations for both
  `rw1` and `gaussian_core`.
- **Prior-predictive null space** (`tests/test_prior_predictive.py`): on a
  $400\;\mathrm{km\,s^{-1}}$ grid, the `gaussian_core` prior's median
  prior-predictive dispersion is $\sim 32\;\mathrm{km\,s^{-1}}$ (compared with
  $\sim 115\;\mathrm{km\,s^{-1}}$ for a uniform distribution) and varies by
  less than $3\%$ across `n_bins` of 20, 40, and 80.
- **Bias** (`tests/test_moment_bias.py`): for a Gaussian truth
  ($\sigma = 40\;\mathrm{km\,s^{-1}}$, $N = 150$, `n_bins` of 20 and 80),
  `gaussian_core` achieves $|\text{kurtosis bias}| < 0.35$ and
  $|\sigma\text{ bias}| < 3\%$, independent of bin count. By contrast, `rw1`
  shows $+1.1$ excess-kurtosis bias and $+4\%$ dispersion bias at `n_bins=80`.

### Deviation Scale (`SIGMA3_RATE`) and Per-Bin Coverage

The RW-3 deviation is standardised with the Sørbye & Rue (2014) constant and
given an exponential penalised-complexity prior (Simpson et al. 2017) with rate
`SIGMA3_RATE = 0.35`. Tightening this rate suppresses the $\sigma_3$ funnel but
degrades per-bin and higher-moment shape coverage even when `v_mean` and
`sigma` remain flat:

| `SIGMA3_RATE` | Per-bin coverage (Gaussian / skew / Student-$t$) | $h_3 + h_4$ mean coverage |
|---|---|---|
| **0.35 (default)** | **0.724 / 0.710 / 0.709** | **0.603** |
| 1.0 | 0.730 / 0.680 / 0.687 | 0.570 |
| 5.0 | 0.716 / 0.609 / 0.646 | 0.393 |
| 10.0 | -- | 0.312 |

![Per-bin and h3+h4 coverage vs. SIGMA3_RATE](images/fig_sigma3_rate.png)

*Per-bin coverage on informative bins and mean $h_3 + h_4$ coverage as a
function of `SIGMA3_RATE`. `SIGMA3_RATE = 0.35` preserves per-bin calibration
across all three truth shapes.*

At `SIGMA3_RATE = 0.35` ($\sigma = 22\;\mathrm{km\,s^{-1}}$, `n_real=100`), 41
of 45 moment-coverage entries fall within the nominal binomial band, with
efficiency $1.13\times$ on `v_mean` and $1.35\times$ on `sigma`. Per-bin
coverage measured on the output of `clip_uncertainties`
(`test_per_bin_losvd_coverage`, `n_real=25`, informative bins only) is $0.724$
(Gaussian), $0.710$ (skew-normal), and $0.709$ (Student-$t$) against the 0.68
nominal target, with no informative bin below 0.30. Empty bins over-cover at
$\sim 0.88$ because of the relative uncertainty floor and are tracked
separately.

In `tests/test_coverage.py` (`n_real=25`, `n_stars=150`, `n_bins=20`),
higher-order moment coverage under `gaussian_core` remains below nominal on
strongly non-Gaussian shapes (bimodal kurtosis $0.320$, Student-$t$ kurtosis
$0.040$, skew-normal skewness/kurtosis $0.000$), while Gaussian truths
over-cover conservatively ($1.000$ in kurtosis, $0.960$ in skewness). That test
is marked `xfail(strict=False)` to track progress on moment-level tail
calibration; `gg_core` reduces the kurtosis bias substantially (see above).

Higher random-walk orders (`rw_order=4, 5`) do not free $h_3$ or $h_4$ because
the null space acts on the log-density rather than the PDF moments (measured
$h_3$ retention stays at $0.13\text{--}0.16$ across orders 3 to 5). `rw_order`
is therefore fixed at 3 by default.

### Sampler Configuration

`KinematicSolver.run()` overrides three NumPyro defaults based on calibration
measurements (exported as constants in `veldist.veldist` and imported directly
by the SBC tests):

| Setting | `veldist` | NumPyro | Rationale |
|---|---|---|---|
| `target_accept_prob` | **0.95** | 0.8 | $\sigma_3$ forms a funnel near zero; at 0.8, 17% of SBC runs fail on low ESS (versus 1% in 100 runs at 0.95). Extra warmup alone does not resolve it. |
| `dense_mass` | **True** | False | Cumulative sums and null-space projection correlate the $d_3$ components. On a 37-bin skew-normal mock ($N = 150$, 4 chains), dense adaptation raises min ESS on `intrinsic_pdf` from 119 to 1188, lowers max $\hat{R}$ from 1.0161 to 1.0015, and runs faster due to fewer leapfrog steps. |
| `num_chains` | **4** | 1 | Multiple chains are required to compute $\hat{R}$ and detect chains stuck in an alternate mode on multimodal LOSVDs. |

To run all 4 chains in parallel on CPU, call `veldist.set_host_devices(4)`
before any other JAX operation.

### Comparison Against a Gaussian MLE Baseline

`veldist.baseline.gaussian_mle` fits an error-convolved two-parameter Gaussian
by maximising $\sum_i \ln \mathcal{N}(v_i \mid \mu, \sqrt{\sigma^2 + \varepsilon_i^2})$.
For a Gaussian truth with known Gaussian errors, this estimator attains the
Cramér-Rao bound.

- **First two moments:** over 60 Gaussian mocks ($N = 150$), the ratio of
  `veldist`'s 68% credible half-width to the analytic Fisher error of the MLE
  is $0.999 \pm 0.003$ for `v_mean` and $1.016 \pm 0.005$ for `sigma`. Across
  all nine truth shapes in `veldist.calibration.make_truths`, all 18
  truth-by-metric comparisons on `v_mean` and `sigma` are statistical ties
  ($\max |t| = 1.41$, agreeing to $\sim 0.05\;\mathrm{km\,s^{-1}}$ against
  $\sim 1\;\mathrm{km\,s^{-1}}$ uncertainties). The non-parametric model pays
  virtually no precision penalty on $V$ and $\sigma$.
- **Distribution shape:** on `bimodal_counter_rotation`, the total variation
  distance from the true LOSVD is $0.0712$ for `veldist` versus $0.2168$ for
  the Gaussian MLE (paired difference $0.1457 \pm 0.0046$ over 20 realisations,
  $t = 31.8$).

### Percentile-to-Gauss-Hermite Mapping

`veldist.calibration.PROXY_TO_GH` records the empirical relation between the
outlier-resistant percentile statistics (`skew_pct`, `kurtosis_pct`) and
Gauss-Hermite coefficients (`h3`, `h4`) for $|h_3| \le 0.15$ and
$|h_4| \le 0.10$. Across smoothly non-Gaussian truths,
$h_4 \approx 0.64 \times \texttt{kurtosis\_pct}$ (four smooth truths spanning
$0.604\text{--}0.659$). A small kinematically cold sub-population
(`cold_disk_component`, 4% mass) flips sign between the two statistics
(`kurtosis_pct = +0.0047`, `h4 = -0.0160`), and `skew_pct_to_h3` rests on only
three eligible truths. For strongly non-Gaussian or multimodal profiles, use
`bimodality_score` or `gauss_hermite_fit` directly.

### Information-Content Recovery Curve

`veldist.calibration.recovery_curve` sweeps Fisher information
$\mathrm{ivar} = \sum_i (\sigma^2 + \varepsilon_i^2)^{-1}$ rather than raw star
count so thresholds transfer across error regimes. On the measured oMEGACat
line-of-sight profile (24,925 stars after quality cuts;
`err_median = 4.00 km/s`, `sigma_min = 13.37 km/s`, `sigma_max = 19.04 km/s`,
`tests/data/omegacat_profile.json`), sweeping six information levels
(`0.1, 0.2, 0.39, 0.8, 1.6, 3.2`) across both dispersions and four shapes
(40 realisations per cell; 1,920 NUTS fits) shows that both `v_mean` and
`sigma` remain calibrated down to `ivar = 0.1` (below typical oMEGACat bin
values of `ivar = 0.39`):

| Metric | Mean coverage | Nominal | CI / CR range | Cells in 99% binomial band |
|---|---|---|---|---|
| `v_mean` | 0.716 | 0.68 | 0.93–1.02 | 48 / 48 |
| `sigma` | 0.657 | 0.68 | 1.03–1.17 | 48 / 48 |

Posterior half-widths on `sigma` sit $3\text{--}17\%$ above the Cramér-Rao
bound, with a mild $-0.2$ to $-0.5\;\mathrm{km\,s^{-1}}$ ($1\text{--}3\%$)
shrinkage bias independent of `ivar`. Standardised skewness and kurtosis
moments remain uncalibrated across the swept range, consistent with the
moment-coverage suite above.

---

## 2D Calibration Suite

The 2D SBC, coverage, and runtime benchmarks below were measured with
`prior="gaussian_core"` (the $\beta = 1$ limit of the current default
`prior="gg_core"`) and `prior="gmrf"`.

### SBC

`tests/test_calibration_2d.py` ($K = 10$, 100 cells, $N = 250$, 500 warmup +
1200 samples, `n_sims=30`) passes all six test quantities with zero failures
for both `gaussian_core` and `gmrf`. As in 1D, the 2D latent field is fully
generative (`z ~ Normal(0, I)` followed by a deterministic Cholesky/GMRF
transform).

### Coverage Across Observing Regimes

`test_coverage_over_mock_realisations_2d` (moment coverage on `mean_x`,
`mean_y`, `sigma_x`, `sigma_y`, and `rho`) and `test_per_cell_losvd_coverage_2d`
evaluate three reference profiles in `veldist.calibration2d` (`HST_BRIGHT`,
`HST_FAINT`, `GAIA_OUTER`) on isotropic and anisotropic tilted truths
(`n_real=25`, `num_warmup=300`, `num_samples=600`, 99% binomial band
$[0.44, 0.92]$):

| Profile | $\varepsilon / \sigma$ | $N_\star$ | $K$ (cells) | Moment coverage | Per-cell coverage | Notes |
|---|---|---|---|---|---|---|
| `HST_BRIGHT` | 0.014 | 400 | 15 (225) | PASS (both truths) | PASS (both truths) | High-precision regime; small intervals expose any bias. |
| `HST_FAINT` | 0.147 | 400 | 15 (225) | PASS (both truths) | PASS (both truths) | Error kernel resolved at $K = 15$. |
| `GAIA_OUTER` | 0.625 | 2000 | 15 (225) | XFAIL | XFAIL | Error-dominated regime ($\varepsilon / \sigma$ above the 1D 0.36 limit). |

All moment estimators add $h^2 / 12$ per axis so they target the continuous
truth moments directly; on an isotropic 1,600-star control, predicted versus
measured pre-correction biases agreed to within $4\%$ across $K = 15, 19, 21$,
and after the correction `sigma_y` bias is $+0.004$ and `rho` bias is $+0.003$
at $K = 15$.

### 2D Runtime and Mixing Benchmark

To verify that plain NUTS scales to realistic 2D grids without variational
approximations, a benchmark on $K = 20$ (400 cells) with $N = 5000$ mock stars
(500 warmup, 1000 samples, 4 CPU chains via `model_2d`) achieved:

| Criterion | Target | Measured | Verdict |
|---|---|---|---|
| Wall time | $< 600\;\mathrm{s}$ | $87.9\;\mathrm{s}$ | PASS |
| $\min(\mathrm{ESS}) / n_{\mathrm{samples}}$ | $> 0.1$ | $3.11$ | PASS |
| $\max(\hat{R})$ | $< 1.01$ | $1.0023$ | PASS |

ESS and $\hat{R}$ were evaluated across `smoothness_sigma`, the latent vector
`z`, and every cell of `intrinsic_pdf` (the limiting quantity).

---

## Reproducing the Validation Suite

The default fast test suite skips full NUTS runs:

```bash
pytest tests/ -v --tb=short -m "not slow"
```

Targeted slow validation suites (each taking tens of seconds to several
minutes; set `XLA_FLAGS="--xla_force_host_platform_device_count=4"` to
parallelise 1D chains on CPU):

```bash
# 1D and 2D gg_core nesting, multinomial floor, and smoke tests
pytest tests/test_gg_core_and_floor.py -v

# 1D SBC
pytest tests/test_calibration.py -m slow -v

# 1D moment and per-bin coverage
pytest tests/test_coverage.py -m slow -v

# 2D SBC
pytest tests/test_calibration_2d.py -m slow -v

# 2D moment and per-cell coverage (3 profiles x 2 priors)
pytest tests/test_coverage_2d.py -m slow -v

# 2D recovery, marginal consistency, and design-matrix tests
pytest tests/test_veldist2d.py -m slow -v

# 2D Dynamite writer and observing-profile tests
pytest tests/test_dynamite2d.py tests/test_calibration2d_profile.py -v
```
