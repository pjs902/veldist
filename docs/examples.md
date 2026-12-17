# Examples

## Example 1: Single-Bin 1D LOSVD Inference

The simplest use case is a single spatial bin containing $N$ stars, each with
a measured radial velocity and uncertainty.

![The core deconvolution problem](images/fig_deconvolution.png)

*(a) The intrinsic LOSVD and a sample of per-star error kernels. (b) The
observed velocity distribution, which is the intrinsic LOSVD convolved with
those kernels. (c) The posterior LOSVD from `veldist`, compared with the truth
from panel (a).*

Panel (b) also shows a single Gaussian fitted directly to the raw velocities.
Its dispersion ($\sigma = 27\;\mathrm{km\,s^{-1}}$) is close to the true
$28\;\mathrm{km\,s^{-1}}$, but a single Gaussian cannot represent two
components and fits straight across the gap between them. The histogram
posterior in panel (c) recovers both peaks.

```python
import numpy as np
import veldist
from veldist import KinematicSolver

# Expose 4 CPU devices before any JAX operation so the 4 NUTS chains run in parallel.
veldist.set_host_devices(4)

rng = np.random.default_rng(42)

# Intrinsic LOSVD: Gaussian with V = 0, sigma = 20 km/s
n_stars = 200
v_int = rng.normal(0.0, 20.0, n_stars)

# Per-star measurement errors
errors = rng.uniform(5.0, 15.0, n_stars)
v_obs = v_int + rng.normal(0.0, errors)

# Set up the velocity grid and run inference (defaults: prior="gg_core", 4 chains)
solver = KinematicSolver()
solver.setup_grid(center=0.0, width=200.0, n_bins=50)
solver.add_data(vel=v_obs, err=errors)
solver.run(num_warmup=500, num_samples=3000, gpu=False)

solver.plot_result()
```

By default, `KinematicSolver.run()` uses `prior="gg_core"`, 4 chains, a dense
mass matrix, and `target_accept_prob=0.95` (see {doc}`validation` for the
sampler measurements behind these defaults). Calling
`veldist.set_host_devices(4)` before any JAX work runs the 4 chains in
parallel; without it, results are identical but take roughly four times longer.

Choose a velocity grid that covers the data comfortably ($\pm 3\sigma_{\mathrm{obs}}$
to $\pm 4\sigma_{\mathrm{obs}}$ is a good starting point) with bin width
$\Delta v = \mathrm{width} / n_{\mathrm{bins}}$ comparable to the typical
measurement error. Bins much narrower than the measurement errors cannot be
resolved by the data; the prior smoothly fills them in while the credible
intervals widen. For real catalogues, `ObservingProfile.from_data` and
`recommend_grid` in `veldist.calibration` derive these grid parameters directly
from the data.

### Recovering a Non-Gaussian LOSVD

Non-Gaussian distributions require no special configuration. For a
two-component LOSVD such as a counter-rotating population or a foreground
contaminant:

```python
# Two-component LOSVD: prograde and secondary populations
n1, n2 = 150, 100
v_int = np.concatenate([
    rng.normal(-30.0, 12.0, n1),   # primary component
    rng.normal(+50.0, 15.0, n2),   # secondary component
])
errors = rng.uniform(8.0, 18.0, n1 + n2)
v_obs = v_int + rng.normal(0.0, errors)

solver = KinematicSolver()
solver.setup_grid(center=10.0, width=250.0, n_bins=60)
solver.add_data(vel=v_obs, err=errors)
solver.run(num_warmup=500, num_samples=3000, gpu=False)

solver.plot_result()
```

Where a Gauss-Hermite expansion would absorb two peaks into large $h_3$ and
$h_4$ terms, the histogram posterior resolves both components directly. When
the smoothed posterior mean has two or more distinct peaks, `bimodality_score`
in `compute_summary` returns $\geq 2$.

![Posterior LOSVD for a two-component system](images/fig_bimodal.png)

*Posterior median (solid) and 68% credible interval (shaded) from a live
`KinematicSolver` (`prior="gg_core"`) run on the two-component example above;
the dashed curve is the true distribution and the grey curves show the two
constituent components.*

---

## Example 2: Batch 1D Inference and Dynamite Export

For Voronoi-binned fields, `fit_all_bins` runs inference on every spatial bin
and `write_dynamite_kinematics` writes the three files required by Dynamite's
`BayesLOSVD` kinematics handler.

### Preparing the Input and Running the Batch Pipeline

`fit_all_bins` accepts a list of dictionaries, one per Voronoi bin:

```python
from veldist import fit_all_bins, write_dynamite_kinematics
from veldist.calibration import ObservingProfile, recommend_grid

bin_data_list = [
    {"vel": bin_velocities[i], "err": bin_errors[i]}
    for i in range(n_spatial_bins)
]

# Optional: derive grid_kwargs directly from the catalogue
profile = ObservingProfile.from_data(all_vel, all_err, star_bin_ids, name="my_cluster")
grid_kwargs = recommend_grid(profile, v_systemic=0.0)

# Solve all bins (defaults: prior="gg_core", multinomial_floor=True)
solvers = fit_all_bins(
    bin_data_list,
    grid_kwargs=grid_kwargs,
    run_kwargs={"num_warmup": 500, "num_samples": 3000, "gpu": False, "seed": 5567},
    min_stars=10,
)
```

Each bin `i` is seeded with `seed + i` so chains across bins are independent.
Bins with fewer than `min_stars` stars (or below an optional `min_ivar`
information threshold) are skipped, returned as `None`, and masked in the
output files.

### Matched Grids for Narrow-Dispersion Bins

Dynamite requires a single shared velocity grid for all bins in its input
table, so that grid must be wide enough for the largest dispersion plus
rotation span in the field. In outer bins with much smaller dispersion, most of
a shared grid can be empty, leaving many uninformative bins to the prior.

Passing an `ObservingProfile` as `match_grid` fits each bin on a narrower grid
sized to its own dispersion and then sums each posterior draw exactly onto the
shared output grid:

```python
from veldist.calibration import OMEGACAT

solvers = fit_all_bins(
    bin_data_list,
    grid_kwargs={"center": 0.0, "width": 600.0, "n_bins": 60},
    match_grid=OMEGACAT,
)
```

Because rebinning is performed sample by sample onto whole output bins,
uncertainties propagate without approximation (a misaligned fitted grid raises
`ValueError`). `solver.fitted_grid` records the grid used for inference while
`solver.grid` holds the shared output grid, so downstream code and the Dynamite
writer work unchanged. Because the cell-mass correction is applied on the
fitted grid prior to summing, `solver.samples["intrinsic_pdf"]` already carries
the within-cell dispersion contribution; `compute_summary`'s `sigma` (which
adds $h^2 / 12$ again) therefore reads slightly high (around 1% at
$h / \sigma = 0.5$) for matched-grid solvers.

### Writing Dynamite Input Files

```python
# voronoi_bin_metadata describes the spatial geometry of the field.
# See write_dynamite_kinematics in the API reference for the required keys.
write_dynamite_kinematics(
    solvers=solvers,
    output_dir="dynamite_input",
    voronoi_bin_metadata=voronoi_bin_metadata,
    bin_flux_mode="nstars",   # defaults: multinomial_floor=True, normalize_rows=False
)
```

This writes three files to `dynamite_input/`:

- `bayes_losvd_kins.ecsv`: one row per fitted bin with alternating `losvd_j`
  and `dlosvd_j` columns in Dynamite's BayesLOSVD ECSV format, where `dlosvd_j`
  is the floored 68% credible half-width.
- `aperture.dat`: pixel grid geometry.
- `bins.dat`: pixel-to-bin map, with skipped bins written as `0`.

With `bin_flux_mode="nstars"`, the `bin_flux` column stores `solver.n_stars`
(the discrete analogue of IFU surface brightness), which Dynamite uses only to
weight `center_v_systemic`. Pass `multinomial_floor=False` to export raw
marginal uncertainties instead of the default multinomial variance floor, and
`normalize_rows=True` if you want every exported ECSV row scaled to unit sum.

### Optional Post-Processing

`fit_all_bins` calls `clip_uncertainties()` automatically so no bin has a zero
uncertainty that would break Dynamite's NNLS matrix setup.

`truncate_losvd()` is an optional repair for bins where edge-bin prior mass is
diagnosed visually (usually caused by an overly wide grid or very few stars).
It is not called by default:

```python
# Inspect a bin before deciding whether truncation is needed
solvers[i].plot_result()

# Apply only when tail contamination is clearly present
solvers[i].truncate_losvd(n_sigma=3.0)
```

---

## Example 3: 2D Proper-Motion Inference

Proper-motion catalogues provide two velocity components per star along with a
per-star $2 \times 2$ measurement covariance matrix. Use `KinematicSolver2D`
from `veldist.veldist2d` (it is not re-exported at the top level of `veldist`).

![2D proper-motion deconvolution: observed scatter vs. recovered posterior density](images/fig_2d_recovery.png)

*(a) Observed proper motions for a tilted, anisotropic true distribution under
`HST_FAINT` errors ($N = 400$), with smooth true density contours overlaid.
(b) Posterior median density from `KinematicSolver2D` (`prior="gg_core"`,
blue shading and contours) against the true density (dashed contours).
(c) Standardised moment residuals $(\hat{\theta} - \theta_{\mathrm{true}}) / \sigma_{\mathrm{post}}$
comparing `veldist` ($\pm 1\sigma$ posterior intervals) against the raw sample
mean, dispersion, and correlation.*

On this single $N = 400$ realisation, both estimators recover the mean closely
(measurement errors have zero mean), while `veldist` cuts the error-driven
inflation on the narrow axis $\sigma_y$ in half ($12.4 \pm 0.5$ versus
$13.0\;\mathrm{km\,s^{-1}}$ naive against a true $11.9\;\mathrm{km\,s^{-1}}$),
recovers the tilt ($\rho = +0.36 \pm 0.04$ against $+0.35$), and provides
calibrated uncertainties on every moment and cell. Over repeated realisations,
`test_per_cell_losvd_coverage_2d` verifies that the per-cell intervals achieve
nominal coverage (see {doc}`validation`). In the very high signal-to-noise
regime (`HST_BRIGHT`, $\varepsilon / \sigma \approx 0.014$), the deconvolved
and raw moments nearly coincide because there is minimal measurement blur to
remove.

```python
import veldist
from veldist.veldist2d import KinematicSolver2D
from veldist.calibration2d import HST_FAINT, recommend_grid_2d

# Or build a profile from your own catalogue with ObservingProfile2D.from_data(...)
grid = recommend_grid_2d(HST_FAINT)

# pm1, pm2: observed proper-motion components (km/s or mas/yr, matching cov).
# cov: per-star (N, 2, 2) measurement covariance matrices (NOT correlation rho).
solver = KinematicSolver2D()
solver.setup_grid(
    center=grid["center"],
    width=grid["width"],
    n_bins=grid["n_bins"],
)
solver.add_data(pm1=pm1, pm2=pm2, cov=cov)
solver.run(num_warmup=500, num_samples=3000, gpu=False)  # defaults to prior="gg_core"
```

`veldist.calibration2d` includes three reference `ObservingProfile2D` profiles
(`HST_BRIGHT`, `HST_FAINT`, and `GAIA_OUTER`) as well as
`ObservingProfile2D.from_data` and `recommend_grid_2d`. `KinematicSolver2D.run`
defaults to `num_samples=3000` because per-bin runtime in single-bin fits is
dominated by XLA compilation, so drawing 3000 samples roughly triples the
effective sample size at minor additional wall time.

### Batch 2D Inference and Dynamite Export

The batch and export workflow mirrors 1D using `fit_all_bins_2d` (in
`veldist.veldist2d`) and `write_dynamite_kinematics_2d` (in
`veldist.dynamite2d`), which writes Dynamite's `ProperMotions` / `Histogram2D`
`.npz` archive along with `aperture.dat` and `bins.dat`:

```python
from veldist.veldist2d import fit_all_bins_2d
from veldist.dynamite2d import write_dynamite_kinematics_2d

solvers_2d = fit_all_bins_2d(
    bin_data_list,  # [{'pm1': ..., 'pm2': ..., 'cov': ...}, ...]
    grid_kwargs={
        "center": (0.0, 0.0),
        "width": grid["width"],
        "n_bins": grid["n_bins"],
    },
    run_kwargs={"num_warmup": 500, "num_samples": 3000, "gpu": False},
    min_stars=10,
    n_jobs=4,        # parallelise over bins with ProcessPoolExecutor (default: 1)
    pad_bucket=256,  # reuse compiled NUTS kernels across bins of similar star count
)

write_dynamite_kinematics_2d(
    solvers=solvers_2d,
    output_dir="dynamite_input_2d",
    voronoi_bin_metadata=voronoi_bin_metadata,  # defaults to multinomial_floor=True
)
```

For large batches with many bins, `pad_bucket=256` avoids recompiling NUTS for
each distinct star count, and `checkpoint_dir="checkpoints/"` saves completed
bins atomically so interrupted runs can resume. Note that `n_bins` must be odd
for Dynamite export (Dynamite's `ProperMotions` reader rejects even counts, and
`ObservingProfile2D.n_bins` always rounds up to an odd integer).

---

## Example 4: Kinematic Summary Maps and Shape Statistics

After a batch 1D run, `compute_summary_maps` computes posterior medians and
68% uncertainties for scalar kinematic summaries in every bin:

```python
from veldist.analysis import compute_summary_maps

maps = compute_summary_maps(solvers)
```

Each metric entry in `maps` contains `'median'` and `'uncertainty'` arrays of
length `n_spatial_bins`, with `NaN` for skipped bins.

### Plotting Kinematic Maps

```python
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

xbin = np.array([meta["xbin"] for meta in voronoi_bin_metadata["bins"]])
ybin = np.array([meta["ybin"] for meta in voronoi_bin_metadata["bins"]])

metrics = [
    ("v_mean", "Mean velocity (km s$^{-1}$)", "RdBu_r"),
    ("sigma", "Dispersion (km s$^{-1}$)", "viridis"),
    ("skewness", "Skewness $\\gamma_1$", "PuOr"),
    ("kurtosis", "Excess kurtosis $\\kappa$", "PuOr"),
]

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, (key, label, cmap) in zip(axes, metrics):
    vals = maps[key]["median"]
    vmax = np.nanpercentile(np.abs(vals), 95)
    norm = (
        mcolors.TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
        if cmap in ("RdBu_r", "PuOr")
        else None
    )
    sc = ax.scatter(xbin, ybin, c=vals, cmap=cmap, norm=norm, s=30)
    plt.colorbar(sc, ax=ax, label=label)
    ax.set_aspect("equal")
    ax.set_xlabel("x (arcsec)")
    ax.set_ylabel("y (arcsec)")
fig.tight_layout()
```

### Relationship to Gauss-Hermite Moments

For modest departures from Gaussianity ($|h_3|, |h_4| \lesssim 0.2$), the
standardised moments from `compute_summary` relate approximately to
Gauss-Hermite coefficients via

$$
h_3 \approx -\frac{\gamma_1}{\sqrt{6}}, \qquad h_4 \approx \frac{\kappa}{\sqrt{24}},
$$

where $\gamma_1 > 0$ (a tail toward high velocities) corresponds to $h_3 < 0$.
`tail_weight` and `bimodality_score` have no Gauss-Hermite counterpart and
identify heavy tails or multiple kinematic components directly.

![Summary metrics on two example LOSVDs](images/fig_summary_metrics.png)

*Left: a symmetric LOSVD with heavy tails (radial anisotropy analogue). Right:
a skewed LOSVD (rotation analogue), annotated with scalar summary metrics.*

![Kinematic maps: recovered rotation, and naive vs. veldist sigma bias against known ground truth](images/fig_kin_maps.png)

*(a) Recovered mean velocity $V$ across a synthetic $5 \times 5$-bin cluster
with a rotating core. (b, c) Dispersion bias relative to the known true
$\sigma(r)$ for the naive sample standard deviation and for `veldist`, which
reduces the mean absolute bias from $2.7$ to $2.3\;\mathrm{km\,s^{-1}}$.*

### Choosing a Shape Statistic

`veldist.analysis` provides three distinct families of shape statistics:

| Function | Quantities returned | Best used when |
| --- | --- | --- |
| `compute_summary` | `skewness`, `kurtosis` (standardised central moments), `tail_weight`, `bimodality_score` | You want ordinary moments or model-free tail diagnostics. Sensitive to a small number of stars in the wings. |
| `compute_percentile_summary` | `skew_pct` (Bowley), `kurtosis_pct` (excess Moors) | You want outlier resistance; a single star in the wings moves these by at most one bin width. |
| `gauss_hermite_fit` | `v_gh`, `sigma_gh`, `h3`, `h4` | You need values on the standard Gauss-Hermite scale for comparison with dynamical-modelling literature. |

These three families are not numerically interchangeable. `skew_pct` and `h3`
share a sign convention and track each other, with the empirical conversion
recorded in `veldist.calibration.PROXY_TO_GH` for modest amplitudes
($|h_3| \le 0.15$, $|h_4| \le 0.10$).

```python
from veldist import compute_percentile_summary, gauss_hermite_fit

pct = compute_percentile_summary(
    solver.samples["intrinsic_pdf"], solver.grid["centers"]
)
gh = gauss_hermite_fit(
    solver.samples["intrinsic_pdf"], solver.grid["centers"]
)
print(f"Bowley skew {pct['skew_pct'][0]:+.3f} +/- {pct['skew_pct'][1]:.3f}")
print(f"GH h3       {gh['h3'][0]:+.3f} +/- {gh['h3'][1]:.3f}")
```
