# Methodology

## Overview

`veldist` recovers the intrinsic velocity distribution of a stellar system from
discrete stellar velocities, each with its own measurement uncertainty. The
method is non-parametric: instead of assuming a Gaussian or a Gauss-Hermite
expansion, it solves for the probability mass in each bin of a fixed velocity
histogram. A smoothness prior regularises the solution, and the strength of
that prior is a free hyperparameter marginalised over during MCMC sampling.
Measurement uncertainties enter the likelihood star by star.

Both the 1D solver (`KinematicSolver`) and the 2D proper-motion solver
(`KinematicSolver2D`) support three smoothness priors:

- `prior="gg_core"` (default): a one-parameter generalized-Gaussian core plus a
  non-parametric smoothness residual (RW-3 in 1D, 8-neighbour GMRF in 2D).
- `prior="gaussian_core"` (legacy): a Gaussian core plus the same residual,
  nested identically inside `gg_core` at $\beta = 1$.
- `prior="rw1"` (1D) / `prior="gmrf"` (2D): legacy first-order smoothness
  priors whose infinite-smoothing limit is a uniform distribution across the
  grid.

All three priors share the same histogram representation, exact design-matrix
likelihood, and NUTS sampler. They differ only in the base shape the posterior
falls back to where the data are sparse.

The closest earlier work is the penalised-likelihood formulation of Merritt
(1997) and Saha & Williams (1994). `veldist` replaces their fixed smoothing
penalty with a generative prior whose scale is inferred, and samples the full
posterior with MCMC rather than computing a point estimate.

---

## The 1D Model

A free histogram of bin weights can represent any velocity distribution, which
is essential when the intrinsic shape is unknown. With only a few stars per
bin, however, unconstrained bin weights overfit shot noise. The smoothing prior
supplies the missing constraint: it defines the preferred shape where the
likelihood is weak, namely in sparsely populated bins and in the wings of the
distribution.

### Histogram Representation

The LOSVD is a vector of probability masses $\mathbf{w} \in \mathbb{R}^K$ on a
fixed grid of $K$ uniform bins of width $\Delta v = h$, satisfying
$\sum_{j=1}^K w_j = 1$. The grid is defined by a central velocity, a total
width, and the number of bins. Choose $h$ to be comparable to the typical
measurement error so that individual bins are resolved by the data.

#### Mass, Not Density

Each $w_j$ is the integral of the intrinsic LOSVD over bin $j$, not the
probability density evaluated at the bin centre $v_j$. The two differ at second
order in the bin width $h$:

$$
\int_{\text{bin } j} f(v)\,\mathrm{d}v \;=\; h\,f(v_j) \;+\; \frac{h^3}{24}f''(v_j) \;+\; O(h^5).
$$

Because $f''$ is negative near the peak and positive in the wings, evaluating a
density at bin centres under-weights the tails and biases the dispersion low at
$O(h^2)$. Three components of `veldist` enforce the mass convention
consistently:

1. **The likelihood** integrates each star's Gaussian error kernel over each
   bin (see *Pre-computing the Design Matrix*). This corresponds to a
   piecewise-constant density $p(v) \approx w_j / h$ within each bin, whose
   continuous variance is $\sum_j w_j (v_j - \mu)^2 + h^2 / 12$.
2. **The parametric core of the prior** is integrated over every bin using
   2-point Gauss-Legendre quadrature (1D) or $2 \times 2$ quadrature (2D) in
   log space (`logsumexp`), rather than evaluated at bin centres.
3. **Reported moments** in `compute_summary` and `compute_moments` add the
   within-cell variance $h^2 / 12$ back (and subtract the uniform fourth
   cumulant $h^4 / 120$ for excess kurtosis), so reported moments estimate the
   continuous distribution rather than a set of point masses at bin centres.

### Smoothing Priors

A flat prior on the histogram is poorly suited to stellar kinematics because
physical velocity distributions are smooth. The priors below differ in what
"smooth" means in the limit of weak data, which directly controls the wings and
low-$N$ bins.

#### Core-Plus-Residual Structure and Null-Space Projection

In both `gg_core` (default) and `gaussian_core`, the latent log-mass vector
$\mathbf{u}$ (mapped to bin masses via $\mathbf{w} = \mathrm{softmax}(\mathbf{u})$)
is decomposed into an unpenalised parametric core plus a penalised
non-parametric deviation:

$$
u(v) = u_{\mathrm{core}}(v) \;+\; \left[w(v) - Q Q^\top w(v)\right],
\qquad w = \mathrm{cumsum}^3(\sigma_3\, d_3).
$$

Here $d_3 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_K)$ is standard-normal white
noise. Three cumulative sums turn $d_3$ into a smooth third-order integrated
random walk (locally a wandering cubic, panel (a) below).

Because a triple-integrated random walk also carries broad constant, linear,
and quadratic trends (panel (b)), adding $w$ directly to the core would make
the core parameters $(v_0, s_0)$ and the quadratic component of $w$
collinear. That degeneracy creates a funnel in the posterior and causes NUTS
divergences. To eliminate it, `veldist` projects $w$ onto the orthogonal
complement of the quadratic polynomials $\{1, v, v^2\}$ on the grid. The matrix
$Q \in \mathbb{R}^{K \times 3}$ is an orthonormal basis for those polynomials,
built once per grid via QR decomposition of Legendre polynomials and cached.
The projection $Q Q^\top w$ is the least-squares quadratic fit to $w$, and

$$
\text{deviation} = w - Q Q^\top w
$$

is the orthogonal residual (panel (c)). It carries no component along $1$, $v$,
or $v^2$, so it cannot trade off with $(v_0, s_0)$ and adds only higher-order
structure on top of the core.

![Detrending w: raw curve, its quadratic fit, and the residual actually used as the deviation term](images/fig_projection.png)

*One draw of $w$ (a), its least-squares quadratic fit $Q Q^\top w$ (b, red),
and the projected residual $w - Q Q^\top w$ (c) added to the core.*

The deviation is standardised by the Sørbye & Rue (2014) generalised-variance
constant so that $\sigma_3$ represents the typical log-density departure from
the core regardless of grid resolution. $\sigma_3$ has a penalised-complexity
prior (Simpson et al. 2017): an exponential distribution with rate
`SIGMA3_RATE = 0.35` and mode at zero. As $\sigma_3 \to 0$, the model shrinks
smoothly to the parametric core, while larger values allow strongly
non-Gaussian or multimodal profiles when the data demand them.

This construction is a discrete, generative counterpart of Merritt's (1997)
roughness penalty
$\int [\mathrm{d}^3/\mathrm{d}v^3 \log N(v)]^2\,\mathrm{d}v$. Every random
variable is a genuine `numpyro.sample` site rather than an unconditioned
`numpyro.factor` penalty, so prior-predictive simulation and simulation-based
calibration match the target posterior exactly.

#### `gg_core` (Default: Generalized-Gaussian Core)

When an intrinsic velocity distribution is systematically platykurtic (for
example, a globular cluster truncated near its escape velocity) or leptokurtic
(heavy radial-anisotropy wings), a fixed Gaussian core forces the entire tail
departure into the high-dimensional residual field ($K - 3$ modes in 1D;
$K_x K_y - 6$ modes in 2D). When the average star count per cell is small
(for instance $N \approx 430$ stars across a $23 \times 23 = 529$-cell 2D grid,
below one star per cell), the high-dimensional Occam factor shrinks $\sigma_3$
toward zero and pulls the wings back toward Gaussian tails, biasing kurtosis
toward $K_{\mathrm{1D}} = 3$ or $K_{\mathrm{2D}} = 2$.

`prior="gg_core"` (`generate_gg_core_curve` in 1D, `generate_gg_core_field_2d`
in 2D) addresses this by adding a single radial shape exponent $\beta > 0$ to
the unpenalised core while keeping the same non-parametric RW-3 / GMRF residual
on top. In 1D, with $d = (v - v_0) / s_0$:

$$
\log p_{\mathrm{core, 1D}}(v) = -\frac{1}{2}\!\left(\kappa_{\mathrm{1D}}(\beta)\, d^2 + \epsilon\right)^{\beta},
\qquad
\kappa_{\mathrm{1D}}(\beta) = 2^{1/\beta}\,\frac{\Gamma\!\left(\frac{3}{2\beta}\right)}{\Gamma\!\left(\frac{1}{2\beta}\right)}.
$$

In 2D, with Mahalanobis radius
$r^2 = (1 - \rho_0^2)^{-1}(d_x^2 - 2\rho_0 d_x d_y + d_y^2)$:

$$
\log p_{\mathrm{core, 2D}}(v_x, v_y) = -\frac{1}{2}\!\left(\kappa_{\mathrm{2D}}(\beta)\, r^2 + \epsilon\right)^{\beta},
\qquad
\kappa_{\mathrm{2D}}(\beta) = 2^{1/\beta - 1}\,\frac{\Gamma(2/\beta)}{\Gamma(1/\beta)}.
$$

Three properties keep this parameterisation well behaved:

1. **Exact decoupling of dispersion and kurtosis.** The analytical scale
   factors $\kappa_{\mathrm{1D}}(\beta)$ and $\kappa_{\mathrm{2D}}(\beta)$
   enforce $\mathbb{E}[d^2] \equiv 1$ (1D) and $\mathbb{E}[r^2] \equiv 2$ (2D)
   for every $\beta > 0$. Thus $s_0$ (or $s_{0x}, s_{0y}, \rho_0$) keeps its
   exact second-moment meaning without curved correlations against $\beta$.
2. **Exact nesting of `gaussian_core` at $\beta = 1$.** At $\beta = 1$,
   $\kappa_{\mathrm{1D}}(1) = \kappa_{\mathrm{2D}}(1) = 1$, and the small
   softening constant $\epsilon = 10^{-4}$ (which keeps gradients $C^\infty$ at
   the origin for $\beta < 1$) adds only a uniform constant $-\epsilon/2$ that
   cancels identically in `softmax`. The weakly informative prior
   $\log \beta \sim \mathcal{N}(0, 0.5^2)$ is centred on the Gaussian model and
   spans platykurtic ($\beta > 1$; e.g. $\beta = 1.5$ gives
   $K_{\mathrm{1D}} = 2.42$, $K_{\mathrm{2D}} = 1.70$) and leptokurtic
   ($\beta < 1$) profiles smoothly.
3. **Consistent cell-mass quadrature.** The core density is integrated over
   each bin or cell by 2-point (1D) or $2 \times 2$ (2D) Gauss-Legendre
   quadrature in log space before adding the projected RW-3 / GMRF residual.

![Generalized-Gaussian core family at constant variance](images/fig_gg_core.png)

*The orthogonal generalized-Gaussian core `prior="gg_core"` across four shape
exponents $\beta$ with $\langle d^2 \rangle \equiv 1$: (a) linear density
showing flat-topped platykurtic ($\beta > 1$) and peaked leptokurtic
($\beta < 1$) cores around the nested Gaussian ($\beta = 1$), and (b)
$\log_{10}$ density showing the sharper escape-velocity cutoff for $\beta > 1$
versus heavier wings for $\beta < 1$.*

#### `gaussian_core` (Legacy Gaussian Core)

Setting `prior="gaussian_core"` fixes $\beta = 1$ in the formulation above,
giving a free Gaussian core $(v_0, s_0)$ in 1D or bivariate Gaussian core
$(v_{0x}, v_{0y}, s_{0x}, s_{0y}, \rho_0)$ in 2D plus the same projected
residual. In the infinite-smoothing limit ($\sigma_3 \to 0$), the posterior
reduces to a Gaussian with the data's own mean and dispersion rather than a
flat histogram.

![Samples from the gaussian_core prior at three deviation scales](images/fig_prior_gaussian_core.png)

*Prior draws for `gaussian_core` at $\sigma_3 = 0$ (an exact Gaussian, left),
$\sigma_3 = 1$ (centre), and $\sigma_3 = 4$ (strongly non-Gaussian, right).*

#### `rw1` (1D) and `gmrf` (2D) (Legacy First-Order Smoothness Priors)

The legacy `prior="rw1"` model places a first-order intrinsic random walk on
the latent log-density $\mathbf{u} \in \mathbb{R}^K$, penalising differences
between adjacent bins:

$$
\log p(\mathbf{u} \mid \sigma_{\mathrm{smooth}}) = -\frac{1}{2\sigma_{\mathrm{step}}^2}
\sum_{i=1}^{K-1} (u_i - u_{i-1})^2 - (K - 1)\log\sigma_{\mathrm{step}} + \mathrm{const.},
$$

with Brownian step scaling $\sigma_{\mathrm{step}} = \sigma_{\mathrm{smooth}}\sqrt{\Delta v}$
so that $\sigma_{\mathrm{smooth}}$ is independent of grid resolution.

Because its infinite-smoothing limit is a **uniform distribution across the
entire grid**, weak data in the wings pull probability mass toward the grid
edges. Kurtosis weights residuals by the fourth power, so small amounts of
prior-driven edge mass create a strong positive kurtosis bias and a dispersion
bias that grows with bin count. The same behaviour occurs in 2D with
`prior="gmrf"`. Both legacy priors are retained for comparison and
reproducibility; see [Validation](validation) for quantitative comparisons.

![Samples from the RW1 random walk prior at three smoothing scales](images/fig_prior.png)

*RW1 prior draws at $\sigma_{\mathrm{smooth}} = 0.02$ (left), $0.1$ (centre),
and $0.5$ (right). Smaller smoothing scales flatten the distribution toward a
uniform histogram.*

In all three priors, the smoothing scale ($\sigma_3$ or
$\sigma_{\mathrm{smooth}}$) is sampled jointly with the bin weights so that the
effective smoothing adapts automatically to the signal-to-noise of each bin.

---

## The Likelihood: Pre-Computed Design Matrix

How a star's measurement error spreads across the velocity grid depends only on
that star's observed velocity and error, not on the trial LOSVD. `veldist`
computes those integrals once before sampling and stores them in a static
design matrix $\mathbf{M}$. Each MCMC step then evaluates the exact likelihood
with a single matrix-vector product.

### The Deconvolution Problem

Each star $i$ has observed velocity $y_i$ and measurement uncertainty
$\varepsilon_i$. Its observation probability given the intrinsic bin masses
$\mathbf{w}$ is the convolution of the histogram with the star's error kernel.
Evaluating a sum of $N K$ exponentials directly at every leapfrog step becomes
expensive for large catalogues.

### Pre-Computing the Design Matrix

Instead, `veldist` builds the $N \times K$ design matrix $\mathbf{M}$ once
before sampling. Entry $M_{ij}$ is the probability of observing star $i$ at
$y_i$ given that its true velocity lies uniformly within bin $j$,
$[c_j - \Delta v / 2,\, c_j + \Delta v / 2]$:

$$
M_{ij} = \Phi\!\left(\frac{c_j + \Delta v / 2 - y_i}{\varepsilon_i}\right)
       - \Phi\!\left(\frac{c_j - \Delta v / 2 - y_i}{\varepsilon_i}\right),
$$

where $\Phi$ is the standard normal CDF. Stars with large $\varepsilon_i$
produce broad rows spanning many bins; stars with small $\varepsilon_i$
concentrate their row into one or two bins.

![Design matrix visualisation](images/fig_design_matrix.png)

*Left: $\mathbf{M}$ for a synthetic sample sorted by measurement uncertainty.
Right: three individual rows illustrating broad constraints from noisy stars
(top) and narrow constraints from precise stars (bottom).*

### Likelihood Evaluation

Given $\mathbf{M}$, the exact log-likelihood is

$$
\ln \mathcal{L}(\mathbf{w}) = \sum_{i=1}^{N} \ln\!\left([\mathbf{M}\mathbf{w}]_i\right).
$$

Evaluating $\mathbf{M}\mathbf{w}$ costs one $O(NK)$ matrix-vector product per
leapfrog step, with no transcendental functions inside the sampling loop.

---

## 2D Extension (`KinematicSolver2D`)

For proper-motion observations, each star has two velocity components
$(v_{x,i}, v_{y,i})$ and a $2 \times 2$ measurement covariance matrix
$\mathbf{\Sigma}_i$. `KinematicSolver2D` (in `veldist.veldist2d`) extends the
1D model onto a $K_x \times K_y$ velocity grid (flattened in row-major order,
$m = i_x K_y + i_y$):

- **Design matrix (`precompute_design_matrix_2d`):** stars with diagonal
  covariances use the exact outer product of two 1D normal CDF differences;
  stars with correlated errors ($\Sigma_{xy} \neq 0$) use exact four-corner
  differences of the bivariate normal CDF via Owen's $T$ function, which stays
  accurate at any error-to-cell-width ratio. The matrix is assembled in chunks
  in float64 and stored in float32.
- **Smoothness prior (`build_gmrf_precision`, `build_gmrf_transform_2d`):**
  an 8-neighbour intrinsic Gauss-Markov random field (GMRF) with edge weight
  $1$ and diagonal weight $1/\sqrt{2}$ on a non-periodic lattice, ridge-regularised
  and Cholesky-factorised ($Q_{\mathrm{reg}} = L L^\top$) once per grid. For
  `gg_core` and `gaussian_core`, the 6-dimensional bivariate quadratic null
  space $\{1, x, y, x^2, xy, y^2\}$ is projected out and scaled by the
  Sørbye-Rue constant. `build_gmrf_transform_2d` precomputes the exact linear
  map $B = s\,(I - Q_{\mathrm{ns}} Q_{\mathrm{ns}}^\top) L^{-\top}$ once per
  grid so every NUTS leapfrog step uses a single matrix-vector product $B z$
  rather than a triangular solve (matching to $< 10^{-13}$).
- **Batch compilation reuse (`pad_bucket`):** in multi-bin 2D runs where star
  counts vary from bin to bin, passing `pad_bucket=256` zero-pads each bin's
  design matrix to the next multiple of 256 with a 0/1 validity mask and reuses
  a compiled NUTS kernel per bucket instead of recompiling XLA for every bin.

---

## Inference

The posterior has one latent dimension per velocity bin or cell plus a small
number of core and smoothing hyperparameters (typically tens of parameters in
1D and several hundred in 2D). Because the model is differentiable, `veldist`
samples it with the No-U-Turn Sampler (NUTS; Hoffman & Gelman 2014) in NumPyro
(Phan et al. 2019).

- **1D (`KinematicSolver.run`):** infers $(v_0, s_0, \log\beta, \sigma_3, d_3)$
  for `gg_core` (omitting $\log\beta$ for `gaussian_core`; using
  $(\mathbf{u}, \sigma_{\mathrm{smooth}})$ for `rw1`). Defaults are
  `num_warmup=500`, `num_samples=3000`, `num_chains=4`, `dense_mass=True`, and
  `target_accept_prob=0.95`.
- **2D (`KinematicSolver2D.run`):** infers
  $(v_{0x}, v_{0y}, s_{0x}, s_{0y}, \rho_0, \log\beta, \sigma_3, z)$ for
  `gg_core` (omitting $\log\beta$ for `gaussian_core`; using
  $(\sigma_{\mathrm{smooth}}, z)$ for `gmrf`). Defaults are `num_warmup=500`,
  `num_samples=3000`, `dense_mass=False`, `target_accept_prob=0.95`, and a
  single chain per bin (with bin-level parallelism via `n_jobs` in
  `fit_all_bins_2d`).

Passing `gpu=True` selects a GPU backend when available. When the star count is
very small ($N_\star \lesssim 20$) or bins are much finer than the typical
measurement error, the posterior becomes prior-dominated and the credible
intervals widen accordingly.

---

## Export Post-Processing: Cell-Mass Correction and Multinomial Floor

`clip_uncertainties()` turns the posterior draws of `intrinsic_pdf` into
per-bin marginal medians $\hat{h}_m$ and 68% credible half-widths
$\sigma_m^{\mathrm{veldist}} = (p_{84} - p_{16}) / 2$ for histogram-based
dynamical codes such as Dynamite. Raw `intrinsic_pdf` posterior samples are
never modified.

### Cell-Mass Correction (`cell_correction=True`)

Because the design-matrix likelihood treats the intrinsic density as uniform
within each cell, a fitted histogram whose continuous density has true variance
$V$ carries point-mass variance $V - h^2 / 12$ at the cell centres. By contrast,
exact cell masses of the continuous truth (which orbit-superposition codes like
Dynamite produce when binning model orbits into the same cells) have
point-mass variance $V + h^2 / 12$.

To put exported histograms on the same footing as Dynamite's binned orbit
models, `clip_uncertainties(cell_correction=True)` (the default) convolves each
posterior draw with the 3-point kernel $[1/12,\, 5/6,\, 1/12]$ along each grid
axis before computing the per-cell medians and credible intervals. This adds
exactly $h^2 / 6$ of point variance per axis while preserving total mass and
mean, and keeps medians and error bars mutually consistent. Moment functions
such as `compute_summary` operate on the raw posterior draws directly and
apply the analytic $h^2 / 12$ correction themselves. When measurement errors
are far smaller than a cell ($\varepsilon / h \lesssim 0.2$), the raw fit
already approaches the true cell masses, so `cell_correction=True` can
over-widen dispersions slightly (around 1–2%); pass `cell_correction=False` to
disable it.

### Multinomial Variance Floor (`multinomial_floor=True`)

Smoothness priors correlate adjacent bins or cells, borrowing strength across
nearby velocity cells and shrinking the marginal per-cell variance below the
independent multinomial sampling variance $h_m / N$, typically by a factor of
$4\text{--}5\times$ in 1D and $10\text{--}50\times$ in 2D (strongest in the
wings).

That shrinkage is exact when the full off-diagonal cell covariance is retained.
Downstream dynamical solvers such as Dynamite's NNLS weight solver, however,
minimise a **diagonal**
$\chi^2 = \sum_m (h_{\mathrm{mod}, m} - \hat{h}_m)^2 / \sigma_m^2$ that drops
off-diagonal covariances. Dropping correlations while keeping
$\sigma_m^{\mathrm{veldist}} < \sqrt{h_m / N}$ double-counts stars across
adjacent cells, over-weights 2D wings relative to peaks, and puts 1D and 2D
histograms on incompatible likelihood scales.

`multinomial_floor=True` is **enabled by default** in `fit_all_bins`,
`fit_all_bins_2d`, `write_dynamite_kinematics`, and
`write_dynamite_kinematics_2d` (pass `multinomial_floor=False` for raw marginal
uncertainties, or call `apply_multinomial_floor(hist, sigma, n_stars)`
directly). It applies a parameter-free independent multinomial variance floor
in normalised probability-mass space:

$$
\sigma_m^{\mathrm{eff}} = S \cdot \max\!\left(
  \frac{\sigma_m^{\mathrm{veldist}}}{S},\;
  \sqrt{\frac{\max(\hat{h}_m / S,\; 1 / N)}{N}}
\right),
\qquad S = \sum_m \hat{h}_m.
$$

Normalising by $S$ and scaling back makes the floor invariant to arbitrary
per-aperture scaling (marginal medians summing to $0.85\text{--}0.95$,
unit-normalised rows, or flux-scaled histograms) and idempotent across repeated
calls. Because a histogram constructed from $N$ stars cannot carry smaller
independent per-cell variance than a multinomial sample of $N$ stars, this
places 1D and 2D diagonal-$\chi^2$ differences on a consistent per-star
log-likelihood scale with no tunable parameters.

---

## Relationship to Prior Work

### Merritt (1997); Saha & Williams (1994)

These papers introduced the design-matrix formulation for recovering an LOSVD
from discrete velocities with a roughness penalty on $\mathbf{w}$, where the
penalty weight $\lambda$ is fixed or selected by cross-validation. `veldist`
replaces the fixed penalty with a generative prior whose scale is marginalised
during sampling, carrying uncertainty in the smoothing strength into the
posterior.

### Falcón-Barroso & Martig (2021): BayesLOSVD

BayesLOSVD performs Bayesian non-parametric LOSVD recovery on integrated-light
IFU spectra with a random-walk prior, requiring stellar templates and
instrumental line-spread deconvolution. `veldist` targets discrete stellar
velocities with per-star errors and needs no spectral templates. Its 1D writer
outputs the BayesLOSVD ECSV format so results pass directly into Dynamite's
`BayesLOSVD` / `histLOSVD` kinematics handler.

### Bovy, Hogg & Roweis (2011): Extreme Deconvolution

Extreme Deconvolution (XD) also incorporates full per-object measurement
covariances, modelling the intrinsic distribution as a Gaussian mixture. A
mixture is compact when the distribution is close to Gaussian or a few
well-separated Gaussians, whereas flat-topped, escape-truncated, or smoothly
skewed distributions require many components. `veldist` represents the
distribution on a velocity histogram with a flexible generalized-Gaussian core
and a smooth non-parametric residual.
