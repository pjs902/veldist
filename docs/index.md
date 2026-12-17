# veldist

Non-parametric Bayesian inference of the line-of-sight velocity distribution
(LOSVD) from discrete stellar velocities.

`veldist` takes individual stellar velocities (1D line-of-sight velocities or
2D proper motions with full $2\times 2$ measurement covariances) and returns a
posterior for the intrinsic velocity distribution as a histogram. The amount of
smoothing is inferred from the data rather than set by hand. The core-plus-residual
priors (`gaussian_core`, the backwards-compatible default, and `gg_core`, a
1-parameter generalized-Gaussian extension recommended for platykurtic /
escape-truncated or heavy-tailed systems) fall back to a parametric velocity
distribution wherever the data say little, instead of to a flat histogram;
[Methodology](theory) explains why that matters.

It is built for resolved stellar kinematics: globular clusters, dwarf
galaxies and the outer halos of nearby galaxies. It includes batch pipelines
for Voronoi-binned 1D and 2D data and writers for Dynamite's `BayesLOSVD` and
`ProperMotions` input formats, including a zero-knob multinomial variance floor
(`multinomial_floor=True`) for diagonal-$\chi^2$ histogram fitting.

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
import veldist
from veldist import KinematicSolver

# Make 4 CPU devices visible, so the 4 sampling chains run in parallel.
# Must come before any other JAX work: the device count is fixed when JAX
# initialises its backend. Results are identical without it, just ~4x slower.
veldist.set_host_devices(4)

# Initialize solver
solver = KinematicSolver()

# Set up velocity grid
solver.setup_grid(center=0.0, width=100.0, n_bins=50)

# Add your observational data
solver.add_data(vel=observed_velocities, err=velocity_errors)

# Run inference (use prior="gg_core" for platykurtic / leptokurtic LOSVDs)
samples = solver.run(num_warmup=500, num_samples=3000, prior="gg_core")

# Plot results
solver.plot_result()
```

## Batch workflow (Voronoi bins) and Dynamite output

`fit_all_bins` runs the full inference on every bin, and
`write_dynamite_kinematics` writes the results as Dynamite `BayesLOSVD`
files (with `fit_all_bins_2d` and `write_dynamite_kinematics_2d` providing the
matching 2D proper-motion path).

```python
from veldist import fit_all_bins, write_dynamite_kinematics

solvers = fit_all_bins(
    bin_data_list,
    grid_kwargs={"center": 0.0, "width": 600.0, "n_bins": 60},
    run_kwargs={
        "prior": "gg_core",
        "num_warmup": 500,
        "num_samples": 3000,
        "gpu": False,
        "seed": 5567,
    },
    min_stars=10,
    multinomial_floor=True,
)

write_dynamite_kinematics(
    solvers=solvers,
    output_dir="dynamite_input",
    voronoi_bin_metadata=voronoi_bin_metadata,
    bin_flux_mode="nstars",
    multinomial_floor=True,
)
```

Bins with fewer than `min_stars` stars come back as `None` and are masked in
`bins.dat`. The Dynamite writer needs `astropy`. [Examples](examples) has a
complete walkthrough, including kinematic maps.

```{toctree}
:hidden:
:caption: Documentation

theory
examples
validation
api
```

## License

MIT License - see LICENSE file for details.
