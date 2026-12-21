# 22-D — Audit of the statistical core (2026-12-21)

Recomputed from the node packs and Test 4 mocks (`dr4std/imbh_diag/t4_injection`). "Pair" = orblib_025_011 (M_BH 3.9e4) minus orblib_026_006 (165). Positive favours no IMBH. Shells: <10, 10-30, 30-100, 100-300, >300".

**Bottom line.** The histogram chi2 cannot carry an M_BH claim: on mocks it prefers the no-IMBH model even when the IMBH model is the truth. Star counts and plain moments pick the truth in 4 of 4 mocks (fixed model histograms). Moments are the simpler replacement, pending one re-solve test.

## Findings, most consequential first

**1. "The histogram chi2 is a fair statistic for M_BH": wrong.** Pair Delta, HST:

| mock (truth, seed) | veldist median | posterior mean | star counts | mean + variance |
|---|---|---|---|---|
| IMBH 0 / 1 | **+26 / +38** | +14 / +26 | -147 / -120 | -54 / -45 |
| null 0 / 1 | +94 / +99 | +84 / +90 | +122 / +140 | +41 / +43 |

- Weights not refit; counts use error-free velocities. Veldist columns include the pack's cell correction.
- With weights refit (HST+MUSE): IMBH truth +14 / +31, null truth +85 / +87. Midpoint +54, not 0. Noise is only 4-9.
- Model-based sigma changes Delta by <= 2, so the offset is in the deconvolved histogram (prior term not isolated).
- Effect: about 54 of the real +119 (HST+MUSE) is method bias. The real value still exceeds both null mocks. **Correcting the bias does not produce an IMBH detection.**

**2. Best-fit model misses the measured dispersions: new.** Model 026_006 minus data, in sigma:
- HST stars: -3.0, -0.8, -2.0, -1.2, -0.1% by shell (statistical error 0.07% at 100-300").
- Gaia pack +3.2 +- 0.3%; MUSE pack +3.4 +- 0.4%.
- HST variance chi2 is 3261 for 2812 values; the mocks at truth give 2239-2503.
- The datasets pull in opposite directions, by about the size of the IMBH signal at 10-30" (2.2%). Mixed stellar masses (doc 20) are a plausible, untested cause.

**3. Marginal medians under-weight the tail and bias against an IMBH (coordinator's lead): not supported.**
- Medians are narrower than means, but the *mean* is the biased one.
- Pack minus raw stars, sigma:

| pack | median | mean |
|---|---|---|
| all stars | +0.1 +0.1 +0.1 +0.2 +0.4% | +0.4 +0.6 +0.6 +0.7 +1.1% |
| cut18.5 | -0.2 0.0 +0.2 +0.7 +1.7% | +1.4 +2.0 +2.4 +3.9 +6.9% |

- Mock tail mass beyond 2.5 sigma, relative to truth, outside 10": median 1.00-1.09, mean 1.07-1.16, counts 0.93-1.04.
- **Do not switch to means.** The cut18.5 median still broadens outward by ~0.7%, with 70 stars per 529 cells. No mock exists.

**4. "sigma is the veldist posterior error": wrong.** The multinomial floor sets 100% of HST, MUSE and RVS cells and 99.9% of Gaia cells. The error is sqrt(max(h,1/N)/N).

**5. "kappa = 0.69 calibrates chi2": unsupported.** It is a slope of chi2 against exact -2lnL over 44 models with a wide chi2 range. Within Delta chi2 < 200 it is 0.48 (r = 0.64), and by dataset 0.56 (Gaia) to 1.49 (MUSE).

**6. The mocks have a flaw.** Stars are drawn uniformly inside cells, but the pack correction assumes a smooth distribution, so mock packs are 1-2% too broad beyond 30". The real pack is not (item 3). The fixed-histogram values in 1 allow for this; the refit values do not.

## Direct answers

- **Chi2 per degree of freedom:** 10830 / 798,003 cells = 0.014: meaningless, most cells are empty. Against mocks: HST 8756 vs 8331-8546; MUSE 796 vs 527-611.
- **One sigma:** aperture noise alone gives Delta chi2 ~0.85 for a dispersion change. The 54 bias and the 115-152 jumps for ~1 degree of viewing angle (doc 04, not recomputed) swamp it.
- **Simpler product:** the real HST pair Delta falls from +138 (histogram) to +27 (moments), but with weights fitted to histograms: indicative only.

## Verdicts

| ingredient | verdict | evidence |
|---|---|---|
| 2D veldist for HST | REPLACE: mean and error-corrected variances per aperture | 1, 4; errors 1.5 vs cells 7.2 km/s |
| gg_core, RW-3, GMRF, floor | CUT with it | 1, 4 |
| 1D veldist (MUSE, RVS), Gaia | same moments, if the test passes | MUSE h4 not measurable per bin (paper text) |
| Laplace, exact per-star | CUT from Paper 1 | not used in the grid chi2 |
| kappa, per-shell tau | CUT; use mock scatter | 5; tau uses the biased IMBH mocks |
| regulariser | ONE LINE | Delta 70.9 to 67.5 for lambda off to 50 |
| mf_wseqp, speed work | ONE LINE | not a science choice |

This changes the agreed "veldist histograms" scope: user's decision.

## Cheapest decisive test

Re-solve the same 20 libraries on real data and 4 mocks with moment rows (mean, <v1^2>, <v2^2>, <v1v2>: linear in the weights, 5 rows instead of 529). 100 solves at 2-12 min each = 3-20 process-hours, no integration but a small DYNAMITE change. First redraw the mocks smoothly within cells. **Pass:** truth preferred in all mocks, midpoint within noise of 0. If it fails, the bulk data give no M_BH statement.

## One page for the reader

Selection and frame; apertures; moments and their errors; orbit weights >= 0; parameters and ranges; mock recovery and the interval from it. The manuscript is stale: it describes lambda = 0.03, T = 2000 and 184 models.

## Holds

Table chi2 (10830.12); lambda insensitivity; real pack dispersions (0.1-0.4%).

## Not checked

Moment fits with refit weights; solver certificates and speed changes; sigma_mc = 2.08 (one grid point); SBC tests; Gauss-Hermite fits; other model pairs; Gaia mocks (none exist).
