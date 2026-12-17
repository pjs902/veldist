# veldist

[![Tests](https://github.com/pjs902/veldist/actions/workflows/tests.yml/badge.svg)](https://github.com/pjs902/veldist/actions/workflows/tests.yml)
[![Documentation Status](https://readthedocs.org/projects/veldist/badge/?version=latest)](https://veldist.readthedocs.io/en/latest/?badge=latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Non-parametric Bayesian inference of 1D line-of-sight velocity distributions
(LOSVDs) and 2D proper-motion velocity distributions from discrete stellar
kinematics.

Given individual stellar velocities (1D radial velocities with per-star errors,
or 2D proper motions with full $2 \times 2$ measurement covariances), `veldist`
recovers the intrinsic velocity distribution as a histogram posterior while
marginalising over a smoothing scale that adapts to the signal-to-noise of the
data. Because inference returns a full MCMC posterior over the distribution
shape, scalar summaries ($V$, $\sigma$, skewness, kurtosis, tail weight, and
Gauss-Hermite $h_3$, $h_4$) and their uncertainties follow directly from the
posterior draws.

`veldist` is designed for resolved stellar kinematics in globular clusters,
dwarf galaxies, and the extended halos of nearby galaxies. Both the 1D and 2D
solvers default to a generalized-Gaussian core prior with a non-parametric
smoothness residual (`prior="gg_core"`, with `prior="gaussian_core"` and
`prior="rw1"` / `"gmrf"` retained as options). The package also provides batch
pipelines for Voronoi-binned fields and writers for Dynamite's 1D `BayesLOSVD`
and 2D `ProperMotions` input formats, with a parameter-free multinomial
variance floor enabled by default (`multinomial_floor=True`) for
diagonal-$\chi^2$ histogram fitting.

Full documentation is hosted on
[Read the Docs](https://veldist.readthedocs.io/en/latest/).

## Installation

Install from source:

```bash
git clone https://github.com/pjs902/veldist.git
cd veldist
pip install -e .
```

For development (including tests and linters):

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import veldist
from veldist import KinematicSolver

# Expose 4 CPU devices to JAX before running any JAX work so the 4 NUTS chains
# run in parallel. Without this call the results are identical, just ~4x slower.
veldist.set_host_devices(4)

solver = KinematicSolver()
solver.setup_grid(center=0.0, width=100.0, n_bins=50)
solver.add_data(vel=observed_velocities, err=velocity_errors)

# Run NUTS inference (defaults: prior="gg_core", num_warmup=500, num_samples=3000)
samples = solver.run()

solver.plot_result()
```

## Batch Fitting and Dynamite Export

`veldist` provides batch pipelines for Voronoi-binned 1D radial velocities and
2D proper motions, along with output writers for Dynamite's `BayesLOSVD` and
`ProperMotions` formats. Both batch and writer functions default to
`prior="gg_core"` and `multinomial_floor=True`.

### 1D LOSVDs (`BayesLOSVD`)

```python
from veldist import fit_all_bins, write_dynamite_kinematics

solvers = fit_all_bins(
    bin_data_list,  # [{'vel': ..., 'err': ...}, ...]
    grid_kwargs={"center": 0.0, "width": 600.0, "n_bins": 60},
    run_kwargs={"num_warmup": 500, "num_samples": 3000, "gpu": False, "seed": 5567},
    min_stars=10,
)

write_dynamite_kinematics(
    solvers=solvers,
    output_dir="dynamite_input",
    voronoi_bin_metadata=voronoi_bin_metadata,
    bin_flux_mode="nstars",  # or "uniform" / "custom"
)
```

### 2D Proper Motions (`ProperMotions`)

```python
from veldist.veldist2d import fit_all_bins_2d
from veldist.dynamite2d import write_dynamite_kinematics_2d

solvers_2d = fit_all_bins_2d(
    pm_bin_data_list,  # [{'pm1': ..., 'pm2': ..., 'cov': ...}, ...]
    grid_kwargs={"center": (0.0, 0.0), "width": (136.0, 136.0), "n_bins": 23},
    run_kwargs={"num_warmup": 500, "num_samples": 3000},
    n_jobs=8,
    pad_bucket=256,  # reuse compiled NUTS kernels across bins in large batches
)

write_dynamite_kinematics_2d(
    solvers=solvers_2d,
    output_dir="dynamite_input_2d",
    voronoi_bin_metadata=voronoi_bin_metadata,
)
```

### Key Defaults and Notes

- **Generalized-Gaussian core prior (`prior="gg_core"`, default in 1D and 2D):**
  adds one orthogonal radial shape parameter $\beta$
  ($\log \beta \sim \mathcal{N}(0, 0.5^2)$) on top of the non-parametric
  RW-3 / GMRF residual. At $\beta = 1$ it reduces identically to
  `prior="gaussian_core"`, while allowing platykurtic (escape-truncated) or
  heavy-tailed distributions without Gaussian-tail bias. Pass
  `prior="gaussian_core"` to reproduce Gaussian-core runs.
- **Multinomial variance floor (`multinomial_floor=True`, default in batch and
  export):** enforces
  $\sigma_{\mathrm{eff}} = \max(\sigma_{\mathrm{veldist}}, \sqrt{\max(\hat{h}, 1/N)/N})$
  in normalised probability-mass space so smoothing-induced covariance between
  adjacent bins does not distort diagonal-$\chi^2$ fits such as Dynamite NNLS.
  Pass `multinomial_floor=False` for raw marginal uncertainties; raw MCMC
  `intrinsic_pdf` draws are never modified.
- **Per-bin seeding:** `fit_all_bins` and `fit_all_bins_2d` seed bin `i` with
  `seed + i` to decorrelate chains across bins.
- **Optional tail truncation:** `truncate_losvd()` is not applied by default and
  should be used only when edge-bin tail contamination is clearly diagnosed.
- **Dependencies:** `write_dynamite_kinematics` requires `astropy`, which is
  installed with the package dependencies.

## License

MIT License. See [LICENSE](LICENSE) for details.

## Citation

A methods paper describing `veldist` is in preparation. If this package is
useful in your research, please cite the paper once available or link to the
[GitHub repository](https://github.com/pjs902/veldist).
