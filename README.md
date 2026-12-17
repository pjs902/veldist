# veldist

[![Tests](https://github.com/pjs902/veldist/actions/workflows/tests.yml/badge.svg)](https://github.com/pjs902/veldist/actions/workflows/tests.yml)
[![Documentation Status](https://readthedocs.org/projects/veldist/badge/?version=latest)](https://veldist.readthedocs.io/en/latest/?badge=latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Non-parametric Bayesian inference of 1D line-of-sight velocity distributions
(LOSVDs) and 2D proper-motion velocity distributions from discrete stellar
kinematics.

Given a set of individual stellar velocities (1D radial velocities or 2D
proper motions with full $2\times 2$ measurement covariances), `veldist`
recovers the intrinsic velocity distribution as a histogram posterior,
marginalising over a smoothing hyperparameter that adapts to the
signal-to-noise of the data. Output is a full MCMC posterior over the
distribution shape, from which scalar summaries ($V$, $\sigma$, skewness,
kurtosis, tail weight) and their uncertainties are derived without additional
assumptions.

Designed for resolved stellar kinematics in globular clusters, dwarf
galaxies, and the extended halos of nearby galaxies. Supports both the
classic `gaussian_core` prior and the 1-parameter generalized-Gaussian core
prior (`prior="gg_core"`, recommended for platykurtic / escape-truncated or
heavy-tailed systems), a batch pipeline for Voronoi-binned data, and writers
for Dynamite's 1D `BayesLOSVD` and 2D `ProperMotions` input formats with an
optional zero-knob multinomial variance floor (`multinomial_floor=True`) for
diagonal-$\chi^2$ histogram fitting.

## Installation

(pypi coming soon)

```bash
pip install -e .
```

Or for development:

```bash
git clone https://github.com/pjs902/veldist.git
cd veldist
pip install -e .
```

## Quick Start

```python
from veldist import KinematicSolver

# Initialize solver
solver = KinematicSolver()

# Set up velocity grid
solver.setup_grid(center=0.0, width=100.0, n_bins=50)

# Add your observational data
solver.add_data(vel=observed_velocities, err=velocity_errors)

# Run inference (use prior="gg_core" for platykurtic/leptokurtic distributions)
samples = solver.run(num_warmup=500, num_samples=1000, prior="gg_core")

# Plot results
solver.plot_result()
```

## Batch fitting and Dynamite export (1D and 2D)

`veldist` includes batch pipelines for Voronoi-binned 1D radial velocities and
2D proper motions, plus writers for Dynamite's `BayesLOSVD` and
`ProperMotions` input formats.

### 1D LOSVDs (`BayesLOSVD`)

```python
from veldist import fit_all_bins, write_dynamite_kinematics

# 1) Solve all bins (skips bins with too few stars as None)
solvers = fit_all_bins(
    bin_data_list,  # [{'vel': ..., 'err': ...}, ...]
    grid_kwargs={"center": 0.0, "width": 600.0, "n_bins": 60},
    run_kwargs={
        "prior": "gg_core",
        "num_warmup": 500,
        "num_samples": 3000,
        "gpu": False,
        "seed": 5567,
    },
    min_stars=10,
    multinomial_floor=True,  # zero-knob floor for diagonal-chi^2 fitting
)

# 2) Write Dynamite inputs (ECSV + aperture.dat + bins.dat)
write_dynamite_kinematics(
    solvers=solvers,
    output_dir="dynamite_input",
    voronoi_bin_metadata=voronoi_bin_metadata,
    bin_flux_mode="nstars",  # or "uniform" / "custom"
    multinomial_floor=True,
)
```

### 2D proper motions (`ProperMotions`)

```python
from veldist.veldist2d import fit_all_bins_2d
from veldist.dynamite2d import write_dynamite_kinematics_2d

solvers_2d = fit_all_bins_2d(
    pm_bin_data_list,  # [{'pm1': ..., 'pm2': ..., 'cov': ...}, ...]
    grid_kwargs={"center": (0.0, 0.0), "width": (136.0, 136.0), "n_bins": 23},
    run_kwargs={"prior": "gg_core", "num_warmup": 300, "num_samples": 1000},
    n_jobs=8,
    pad_bucket=256,          # reuse compiled NUTS kernels across bins
    multinomial_floor=True,  # floor sigma at sqrt(max(h, 1/N) / N)
)

write_dynamite_kinematics_2d(
    solvers=solvers_2d,
    output_dir="dynamite_input_2d",
    voronoi_bin_metadata=voronoi_bin_metadata,
    multinomial_floor=True,
)
```

Notes:

- `prior="gg_core"` adds one orthogonal radial shape parameter $\beta$ ($\log\beta \sim \mathcal{N}(0, 0.5^2)$) that nests `prior="gaussian_core"` identically at $\beta = 1$, preventing Gaussian-tail kurtosis bias on platykurtic (escape-truncated) or heavy-tailed systems while retaining the full non-parametric RW / GMRF residual.
- `multinomial_floor=True` applies the parameter-free floor $\sigma_{\mathrm{eff}} = \max(\sigma_{\mathrm{veldist}}, \sqrt{\max(\hat{h}, 1/N)/N})$ in normalised mass space, preventing smoothing-induced variance shrinkage from distorting diagonal-$\chi^2$ fits such as Dynamite NNLS.
- `fit_all_bins` and `fit_all_bins_2d` seed bin `i` with `seed + i` to decorrelate chains across bins.
- `truncate_losvd()` is optional and intended only for diagnosed tail contamination cases.
- `write_dynamite_kinematics` requires `astropy` (included in project dependencies).

## License

MIT License - see LICENSE file for details.

## Attribution

This will eventually be described in a paper. If this code is useful for your research, please cite the paper (when available) or the GitHub repository.
