# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Task Tracking

Open work items live in `TASKS.md`. Update it directly when tasks are added
or completed.

## Session Completion

1. Update `TASKS.md` for anything completed or newly needed.
2. Run quality gates (if code changed) — tests, linters, builds.
3. Commit and push all project work: nothing may live only in temp dirs, worktrees, agent scratch or on the nodes.

## Build & Test

```bash
uv sync --extra dev

# Fast tests only (excludes full MCMC runs)
uv run pytest tests/ -v --tb=short -m "not slow"

# Run a single test
uv run pytest tests/test_basic.py::test_setup_grid -v

# Full test suite including slow MCMC inference tests
uv run pytest tests/ -v --tb=short
```

Slow tests (`@pytest.mark.slow`) run actual NUTS sampling. **CI does not run them** — `KinematicSolver.run` defaults to `num_chains=4`, which a GitHub runner serialises, making the suite hours rather than minutes. They are `workflow_dispatch`-only (Actions tab → Run workflow).

**Run them before merging anything that touches the model, the prior, or the sampler — on an astronode (launch.sh), not the laptop** (laptop RAM; the full suite in one process reached 32 GB):

```bash
# Make the 4 chains parallel; without this they serialise and it is ~4x slower.
# The flag must be set in pytest's OWN process: numpyro.set_host_device_count
# mutates XLA_FLAGS in the calling interpreter, so setting it in a separate
# `python -c` beforehand does nothing at all.
XLA_FLAGS="--xla_force_host_platform_device_count=4" uv run pytest tests/ -v --tb=short -m slow
```

The gates that matter most there are `test_sbc_calibration` (`rw1` and `gaussian_core` only; the default `gg_core` is not covered) and `test_per_bin_losvd_coverage`. Note the `rtk` pytest wrapper can report exit 0 on a failing run and has misreported collection, so read the summary line rather than trusting `$?`; `rtk proxy pytest ...` gives unfiltered output.

## Architecture

`veldist` infers the intrinsic Line-of-Sight Velocity Distribution (LOSVD) from discrete stellar velocities with per-star measurement errors. The core idea: pre-compute a static design matrix M (N_stars × N_bins) that encodes the convolution of each star's Gaussian measurement error with each velocity bin, then infer the bin weights via NUTS MCMC.

**Source layout:** `src/veldist/`
- `veldist.py` — 1D inference logic: `precompute_design_matrix`, `model` / `model_gaussian_core` / `model_gg_core`, `apply_multinomial_floor`, `KinematicSolver`, `fit_all_bins`, `write_dynamite_kinematics` (Dynamite ECSV/aperture/bins output)
- `veldist2d.py` — 2D (proper-motion) bivariate deconvolution: `setup_grid_2d`, `precompute_design_matrix_2d`, `build_gmrf_precision`, `build_gmrf_transform_2d`, `model_2d`, `model_gaussian_core_2d`, `model_gg_core_2d`, `KinematicSolver2D`, `fit_all_bins_2d` (with `pad_bucket` caching and `multinomial_floor`)
- `dynamite2d.py` — DYNAMITE 2D (`ProperMotions`/`Histogram2D`) output writer (`write_dynamite_kinematics_2d`: `.npz`, `aperture.dat`, `bins.dat`)
- `fitstat.py` — reference per-star likelihood and Laplace-approximation fit statistics (`stat_exact`, `laplace_terms`, `laplace_rows`, `stat_laplace`, `sharpen_matrix`, `stat_diag`, and relative-mode shift helpers)
- `analysis.py` — post-inference statistics. Three families, deliberately not
  interchangeable: `compute_summary` (ordinary moments, primary API, 10 scalars
  per bin), `compute_percentile_summary` (robust Bowley/Moors analogues), and
  `gauss_hermite_fit` (literature-comparable h3/h4). Each has a `_maps` batch
  variant. Helpers: `cdf_percentile`, `tail_weight`, `bimodality_score`,
  `half_68ci`. `compute_moments` is legacy.
- Supporting modules: `binning.py` (spatial binning), `baseline.py` (baseline estimators), `calibration.py` and `calibration2d.py` (1D/2D SBC and recovery calibration harnesses).

**Key data flow:**
1. `KinematicSolver.setup_grid(center, width, n_bins)` — defines the velocity histogram grid
2. `KinematicSolver.add_data(vel, err)` → `precompute_design_matrix` — bakes observations into M once (avoids recomputing per MCMC step)
3. `KinematicSolver.run(prior=...)` — NUTS on `model_gg_core` (default: 1-parameter orthogonal generalized-Gaussian core + RW-3 deviation; nests `gaussian_core` identically at `beta=1`), `model_gaussian_core` (legacy Gaussian core), or `model` (legacy RW1), yielding `intrinsic_pdf` (probability mass per bin, sums to 1, `= softmax(x)`). In 2D (`KinematicSolver2D`), `prior="gg_core"` is also the default (with `prior="gaussian_core"` and `"gmrf"` retained as options), using the precomputed `B @ z` GMRF deviation transform (`build_gmrf_transform_2d`) and optional `pad_bucket` compilation caching (`pad_bucket=None` default; use e.g. `256` for large multi-bin runs).
4. `KinematicSolver.clip_uncertainties(multinomial_floor=...)` — post-processes samples into per-bin median + half-68CI, with relative/absolute floors (preventing Dynamite NNLS zeros). Batch and writer paths (`fit_all_bins`, `write_dynamite_kinematics`, `fit_all_bins_2d`, `write_dynamite_kinematics_2d`) default to `multinomial_floor=True` (`apply_multinomial_floor`, enforcing $\sigma_{\rm eff} = \max(\sigma_{\rm veldist}, \sqrt{\max(\hat{h}, 1/N)/N})$ in normalised mass space for diagonal-$\chi^2$ fitting in both 1D and 2D; pass `multinomial_floor=False` for raw marginal uncertainties; raw `intrinsic_pdf` posterior samples are untouched).
5. `write_dynamite_kinematics(solvers, output_dir, voronoi_bin_metadata)` — writes three Dynamite input files: ECSV kinematics, `aperture.dat`, `bins.dat`

   **The writers do no frame handling and no frame validation** — `angle_deg` and the sky orientation of the positions/PM components are written verbatim and are entirely the caller's responsibility. Two ways to get this wrong, both of which silently invert fitted rotation while leaving surface brightness and sigma looking correct:
   - `angle_deg` is `-theta_maj` with `theta_maj` the *receding* major axis measured CCW from +x **in the caller's own frame**. Dynamite's docs phrase it as `90 - position_angle`, but that is `pafit`'s angle on the same x/y/v — *not* a sky PA. The two agree only mod 180.
   - Dynamite's projection is right-handed with the LOS along `x' x y'`, so `(x, y, v_los)` must be right-handed; with y=North and v receding-positive that means **x-East**. `pm2` (minor-axis component) flips sign under an East/West mirror, `pm1` does not.

   The consumer that gets this right, with the full derivation and sources, is `omegaCen/dynamite_dataprep/dynamite_frame.py`.

**Batch pipeline:** `fit_all_bins(bin_data_list, grid_kwargs, run_kwargs)` runs steps 1–4 for every Voronoi bin, skipping bins below `min_stars=10` (returns `None` at that index). Uses `base_seed + bin_index` to decorrelate chains.

**Important conventions:**
- `intrinsic_pdf` samples are **probability mass** (dimensionless, each row sums to 1), not density. Convert to density by dividing by `grid["width"]` for plotting.

  **This is a hard invariant, not a labelling choice, and it is easy to violate silently.** The design matrix M is built by *integrating* each star's error kernel over each cell (exact erf differences in 1D and diagonal 2D; exact bivariate-CDF differences for correlated 2D errors). So the likelihood `M @ intrinsic_pdf` is dimensionally correct only if `intrinsic_pdf` is mass. Any code that produces a cell value by *evaluating a density at the cell centre* and then normalising has silently substituted density-at-a-point for mass, and the two differ at second order:

  ```
  mass = int_cell f  ~=  h * f(centre) + (h^3/24) * f''(centre)
  ```

  Because `f''` is positive in the tails and negative near the peak, centre-sampling under-weights the tails and **under-estimates the dispersion by O(h^2)**. The failure mode is nasty: it is invisible on fine grids, scales away as you refine (so it looks like a resolution problem you can buy your way out of), and biases *second* moments while leaving means untouched.

  This exact bug once lived in `generate_gaussian_core_field_2d`, where `softmax(-quad/2)` produced the Gaussian density at cell centres rather than its cell mass, making the free core systematically narrower than intended (fixed by 2x2 Gauss-Legendre quadrature).

  **When writing or reviewing any code that builds a per-cell quantity, state which one it is.** If it is mass and comes from a smooth density, it needs cell integration (exact, quadrature, or the second-order `+ (h^2/24) f''/f` term), not point evaluation. The same question applies to anything comparing model output against an analytic truth: `_discretised_truth_moments` integrates the truth over cells for precisely this reason.
- Marginal per-bin medians from `clip_uncertainties` intentionally sum to 0.85–0.95, not 1 — this is expected because marginals are taken independently from a joint simplex posterior.
- `truncate_losvd()` is an optional repair step for diagnosed tail contamination; it is not called by `fit_all_bins` and should be avoided unless there is a clear reason.
- `compute_moments` is a legacy function; prefer `compute_summary` for new code.

**Dynamite output format** is documented in `context/dynamite_format_spec.md`.

## Linting, Typing & Plotting Guardrails

- Run Python, linters, type checks, and tests through `uv run` (`uv run ruff format`, `uv run ruff check --no-cache`, `uv run ty check`, `uv run pytest -q -m "not slow"`).
- **Never commit raw Gaia DR4 data or private manuscript drafts** to public `veldist` `main`.
- **Figures:** Strictly inherit `~/.matplotlib/matplotlibrc` with **zero `rcParams` overrides**, Machado-2009 CVD + grayscale safety, vector PDF + visually inspect every output PNG with the Read tool.

## Paper scope (user, re-confirmed 2026-12-20)

- **Paper 1** (`oMEGACat XII`, `/Users/pesmith/research/oCen_Dynamite_Paper_I/sample701.tex`) is **veldist-based**:
  per-aperture veldist LOSVD/PM histograms, DYNAMITE histogram chi2, a model grid explored with the GP surrogate
  (Grid v3 work: node `dr4std/grid_v3`). Baseline HST pack (user, 2026-12-21): F814W < 18.5 (photometry-file magnitudes), chosen in
  doc 20 because fainter stars are kinematically hotter (equipartition) and bias the all-magnitude pack; the all-magnitude pack is a
  robustness check. The paper must show the tests that justify this (doc 20). The tracer density is being rebuilt to match the bright
  sample (doc 21). The next
  Paper 1 grid frees the triaxiality p.
- **Paper 2** is the exact per-star likelihood for the multi-population (popdyn) modelling; parked until Paper 1 is done.
- `experiments/fitstat/paper1_grid_v3/` (despite its name) holds a Gemini exact-likelihood detour on a bright-star
  pack ("Grid v4/v5 exact-LL", Cored vs CMC-5e3). It is **not Paper 1**. Reusable for Paper 2: the Lagrange-dual
  convergence certificate (`node_code/`), the GP profile code, mock-refit tooling (`mocks/`), the chaos indicator,
  the per-model fast-star term. Its audit is `AUDIT_2026-12-20_gemini_looseness.md`.
- Fast stars: the axis-averaged triaxial potential in `fast_star_bounds.py` is accurate to <=0.03% in v_esc
  (`data/fast_star_axis_check.json`); the box-orbit-chaos explanation of a low-M_BH step was tested and is not supported.
