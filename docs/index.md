# veldist

Non-parametric Bayesian inference of 1D line-of-sight velocity distributions
(LOSVDs) and 2D proper-motion velocity distributions from discrete stellar
kinematics.

`veldist` takes individual stellar velocities (1D radial velocities with
per-star uncertainties, or 2D proper motions with full $2 \times 2$ measurement
covariances) and returns a posterior over the intrinsic velocity distribution
represented as a histogram. The smoothing scale is inferred from the data
rather than fixed by hand. The default prior (`prior="gg_core"`, a
one-parameter generalized-Gaussian core plus a non-parametric smoothness
residual that reduces identically to `prior="gaussian_core"` at $\beta = 1$)
falls back to a smooth parametric distribution where the data are sparse,
rather than to a uniform histogram. See [Methodology](theory) for the full
formulation.

The package is designed for resolved stellar kinematics in globular clusters,
dwarf galaxies, and the extended halos of nearby galaxies. It includes batch
pipelines for Voronoi-binned 1D and 2D datasets and output writers for
Dynamite's `BayesLOSVD` and `ProperMotions` input formats, with a
parameter-free multinomial variance floor (`multinomial_floor=True`) enabled by
default for diagonal-$\chi^2$ fitting.

## Installation

Install from source:

```bash
git clone https://github.com/pjs902/veldist.git
cd veldist
pip install -e .
```

## Quick Start

```python
import veldist
from veldist import KinematicSolver

# Expose 4 CPU devices to JAX so the 4 NUTS chains run in parallel.
# Must be called before any other JAX work; results are identical without it,
# just ~4x slower.
veldist.set_host_devices(4)

solver = KinematicSolver()
solver.setup_grid(center=0.0, width=100.0, n_bins=50)
solver.add_data(vel=observed_velocities, err=velocity_errors)

# Run NUTS inference (defaults: prior="gg_core", num_warmup=500, num_samples=3000)
samples = solver.run()

solver.plot_result()
```

## Batch Workflow and Dynamite Export

`fit_all_bins` runs the inference pipeline over a list of Voronoi bins
(defaulting to `prior="gg_core"` and `multinomial_floor=True`), and
`write_dynamite_kinematics` writes Dynamite `BayesLOSVD` inputs. The 2D
proper-motion equivalents are `fit_all_bins_2d` in `veldist.veldist2d` and
`write_dynamite_kinematics_2d` in `veldist.dynamite2d`.

```python
from veldist import fit_all_bins, write_dynamite_kinematics

solvers = fit_all_bins(
    bin_data_list,
    grid_kwargs={"center": 0.0, "width": 600.0, "n_bins": 60},
    run_kwargs={"num_warmup": 500, "num_samples": 3000, "gpu": False, "seed": 5567},
    min_stars=10,
)

write_dynamite_kinematics(
    solvers=solvers,
    output_dir="dynamite_input",
    voronoi_bin_metadata=voronoi_bin_metadata,
    bin_flux_mode="nstars",
)
```

Bins with fewer than `min_stars` stars are returned as `None` and masked in
`bins.dat`. See [Examples](examples) for single-bin 1D and 2D walkthroughs,
matched grids, and kinematic summary maps.

```{toctree}
:hidden:
:caption: Documentation

theory
examples
validation
api
```

## License

MIT License. See the `LICENSE` file in the repository for details.
