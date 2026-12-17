# API Reference

## Core Module

Includes 1D inference (`KinematicSolver`, `fit_all_bins`,
`write_dynamite_kinematics`), priors (`model`, `model_gaussian_core`,
`model_gg_core`, `generate_gg_core_curve`), and the shared 1D/2D
`apply_multinomial_floor` helper.

```{eval-rst}
.. automodule:: veldist.veldist
   :members:
   :undoc-members:
   :show-inheritance:
```

## Analysis Module

```{eval-rst}
.. automodule:: veldist.analysis
   :members:
   :undoc-members:
   :show-inheritance:
```

### Shape statistics

`compute_summary`, `compute_percentile_summary`, and `gauss_hermite_fit` are
three separate, non-interchangeable families of shape statistics; see
{doc}`examples` for how to choose between them.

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

## 1D Calibration Module

```{eval-rst}
.. automodule:: veldist.calibration
   :members:
   :undoc-members:
   :show-inheritance:
```

## 2D (Proper-Motion) Module

Includes `KinematicSolver2D`, `fit_all_bins_2d` (with `prior="gg_core"`,
`pad_bucket`, and `multinomial_floor`), `model_gg_core_2d`,
`generate_gg_core_field_2d`, `build_gmrf_transform_2d`, and
`apply_multinomial_floor`.

```{eval-rst}
.. automodule:: veldist.veldist2d
   :members:
   :undoc-members:
   :show-inheritance:
```

## 2D Calibration Module

```{eval-rst}
.. automodule:: veldist.calibration2d
   :members:
   :undoc-members:
   :show-inheritance:
```

## 2D Dynamite Writer Module

```{eval-rst}
.. automodule:: veldist.dynamite2d
   :members:
   :undoc-members:
   :show-inheritance:
```
