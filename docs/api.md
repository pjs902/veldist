# API Reference

## Core 1D Module

Provides single-bin and batch 1D inference (`KinematicSolver`, `fit_all_bins`,
`write_dynamite_kinematics`), the 1D priors (`model_gg_core`,
`generate_gg_core_curve`, `model_gaussian_core`, `generate_gaussian_core_curve`,
`model`, `generate_smooth_curve`), and the shared `apply_multinomial_floor`
helper.

```{eval-rst}
.. automodule:: veldist.veldist
   :members:
   :undoc-members:
   :show-inheritance:
```

## Analysis Module

Post-inference summary statistics and kinematic map builders.

```{eval-rst}
.. automodule:: veldist.analysis
   :members:
   :undoc-members:
   :show-inheritance:
```

### Shape Statistics

`compute_summary`, `compute_percentile_summary`, and `gauss_hermite_fit`
represent three separate, non-interchangeable families of shape statistics; see
{doc}`examples` for guidance on choosing between them.

```{eval-rst}
.. autofunction:: veldist.analysis.compute_summary
   :no-index:
.. autofunction:: veldist.analysis.compute_percentile_summary
   :no-index:
.. autofunction:: veldist.analysis.compute_percentile_summary_maps
   :no-index:
.. autofunction:: veldist.analysis.gauss_hermite_fit
   :no-index:
```

## 2D Proper-Motion Module

Provides `KinematicSolver2D`, `fit_all_bins_2d` (with `prior="gg_core"`,
`pad_bucket`, and `multinomial_floor`), `setup_grid_2d`,
`precompute_design_matrix_2d`, `build_gmrf_precision`,
`build_gmrf_transform_2d`, and the 2D NumPyro models (`model_gg_core_2d`,
`model_gaussian_core_2d`, `model_2d`).

```{eval-rst}
.. automodule:: veldist.veldist2d
   :members:
   :undoc-members:
   :show-inheritance:
```

## 2D Dynamite Writer Module

Writes Dynamite `ProperMotions` / `Histogram2D` inputs (`.npz`, `aperture.dat`,
`bins.dat`) from fitted `KinematicSolver2D` objects.

```{eval-rst}
.. automodule:: veldist.dynamite2d
   :members:
   :undoc-members:
   :show-inheritance:
```

## Spatial Binning Module

Information-content callbacks for `vorbin` (`make_ivar_sn_func`, `target_ivar`).

```{eval-rst}
.. automodule:: veldist.binning
   :members:
   :undoc-members:
   :show-inheritance:
```

## Baseline Estimators Module

Parametric reference estimators (`gaussian_mle`) used for validation and
profile measurement.

```{eval-rst}
.. automodule:: veldist.baseline
   :members:
   :undoc-members:
   :show-inheritance:
```

## 1D Calibration Module

Observing profiles, mock truth libraries, coverage/efficiency calibration, and
information-content recovery curves for 1D LOSVDs.

```{eval-rst}
.. automodule:: veldist.calibration
   :members:
   :undoc-members:
   :show-inheritance:
```

## 2D Calibration Module

Observing profiles, mock truths, grid recommendations, and recovery curves for
2D proper-motion deconvolution.

```{eval-rst}
.. automodule:: veldist.calibration2d
   :members:
   :undoc-members:
   :show-inheritance:
```

## Reference Fit-Statistic Module

Offline reference statistics for scoring model histograms against discrete
stellar observations (`stat_exact`, `laplace_terms`, `laplace_rows`,
`stat_laplace`, `sharpen_matrix`, `stat_diag`, and relative-mode shift helpers).

```{eval-rst}
.. automodule:: veldist.fitstat
   :members:
   :undoc-members:
   :show-inheritance:
```
