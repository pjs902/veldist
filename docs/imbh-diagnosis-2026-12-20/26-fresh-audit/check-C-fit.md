# Second check C: the fit terms (claims 1 to 5)

2026-12-24. Second version: the first (15:57 UTC) had no node access and is replaced. All numbers below are from my own scripts on node 13
unless marked (02), (05), (12) = the first-round auditors. Scripts and logs: `$N/tmp/audit26/check-C-fit/`. **No refits: orbit weights are fixed everywhere.**

| claim | ruling | my number | effect |
|---|---|---|---|
| 1. HST term too hot, about half the likelihood | **CONFIRMED for the old density; not for the new one** | 192 against 381 exact (old); 297 against 402 (new) | best M/L +0.03 / +0.04 (old), **+0.002 / +0.003 (new)** |
| 1b. Fitted model + 1% flat repairs it | **REFUTED as a full repair** | good at low M/L, worse at high M/L: -121 against -15 exact | M/L then 0.01-0.03 too high |
| 2. Sets prefer different velocity scales | **CONFIRMED, smaller than stated** | chi2 26 to 38 for 3, not 74 | much weaker in the current model; cause only narrowed down |
| 3. Light terms cost 40 / 63 / 105 | **CONFIRMED**; "density cannot be kept" **REFUTED** | 39.6 / 63.1 / 104.7 | a cost of chosen errors; effect on D unknown |
| 4. Edge bins zeroed in the solver only | mismatch **CONFIRMED**, effect **none** | kinchi2 changes by <= 0.001 | none |
| 5. "Beats the null by 71" is reversed | numbers **CONFIRMED**, "reversed" **UNDECIDED** | +9.3 against +21.5, but the scan of the core is not bracketed | drop the 71; do not claim the opposite |

## 1. HST expansion point (c1.py: 102,456 stars, F814W < 18.5, 1406 apertures, 27 refits)

- Dispersion of the pooled point over that of the fitted 40" core: 1.045 (R < 30"), 1.067, 1.082, 1.093, 1.125 (> 300"); 5-95% of apertures 1.06-1.12. As (02) says.
- -2 ln L over all radii (mode fullreal), relative to the 40" core at M/L 2.50 (old) or 2.40 (new):

| model | exact | quadratic used | fitted model + 1% flat |
|---|---|---|---|
| old density, 40" core, M/L 2.40 / 2.60 | +381 / -15 | +192 / +12 | +347 / **-121** |
| old, CMC, 2.30 / 2.35 / 2.40 | +244 / +86 / -17 | +129 / +56 / +6 | +238 / +87 / -42 |
| new density, 40" core, 2.30 / 2.50 | +402 / -4 | +297 / -39 | +427 / -78 |
| new, CMC, 2.20 / 2.30 / 2.40 | +299 / -13 / +29 | +229 / -5 / -18 | +338 / -23 / -42 |
| new, CMC + 1 / 2 / 3e4 | +22 / +89 / +137 | +27 / +88 / +129 | +18 / +95 / +154 |

- My sums agree with the solver's `hst_q` to 3 for the M/L scans, but differ by up to 25 for black hole models (I left out the stars of 18.5-19.5 at R < 30").
- Best M/L of all data with the exact HST part: old density 2.480 -> 2.510 (40" core) and 2.349 -> 2.390 (CMC), as (02). **New density 2.417 -> 2.419 and 2.298 -> 2.301.**
  (02) did not test the new density, on which R2-6 to R2-9 rest. There the M/L choice stands.
- D at R < 30": exact and quadratic differ by at most 4.5 (new density). The scorer uses the exact form, so D is not affected directly.
- Repair: one fitted model + 1% flat moves the error to the high M/L side (best M/L 2.524 / 2.423 / 2.431 / 2.313 against 2.510 / 2.390 / 2.419 / 2.301 exact).
  5% flat, or a fitted model pooled over neighbours, is no better at high M/L (-75 to -108 against -15). 0.1% flat fails completely (errors in the thousands).

## 2. Velocity scales (c2.py: Gaussian likelihood from model means and covariances; c2b.py: histogram likelihood, own scan)

| set (null model of Grid v3), change in % | Gaussian | histogram, flat share 0.1% in all sets | (02) |
|---|---|---|---|
| HST F814W < 18.5 | -1.08 +- 0.15 | -1.37 +- 0.22 | -1.69 |
| Gaia | -2.55 +- 0.30 | -3.51 +- 0.36 | -3.75 |
| MUSE | -2.61 +- 0.46 | -3.99 +- 0.55 | -4.39 |
| RVS | -2.1 +- 2.0 | -4.1 +- 2.4 | -5.0 |
| chi2 for one common factor | **26** | **38** | 74 |

- Part of the 74 comes from unequal treatment: (02) gives Gaia, MUSE and RVS 1% of flat distribution. At 1% in all my sets chi2 is 53; the data prefer 0.1% or less.
- *It is not one scale per set; it depends on radius.* MUSE: -0.8 +- 1.1 at 60-120", -6.6 +- 0.9 at 200-300", -14 +- 3 in the six edge apertures. HST there: -0.6, -2.3, -2.6.
- *Means, frames, perspective:* no. With the mean of each aperture left free the factors move by at most 0.4.
- *Stellar mass:* no. HST stars brighter than 17.5, like the MUSE stars, give -1.86 +- 0.32 against -1.37 for < 18.5. That is 0.5 of the 2.6 between HST and MUSE.
- *Star errors:* can matter for Gaia. At 300-380" Gaia gives -8.0 +- 1.3 and HST -2.6 +- 1.1: the same components at the same radius (only 3 Gaia apertures).
  Gaia variances x 0.7 raise its factor by 1.2, MUSE variances x 0.7 by 1.1; that cannot give -14 at the MUSE edge.
- *Models:* a good part. For the current best model (new density, CMC, M/L 2.3) HST gives -0.17 +- 0.09 and MUSE -1.9 +- 0.6 (-1.5 +- 0.6 without the edge apertures): 2-3 sigma.
  Caution: the fitted histograms are lumpy, which pulls the factor to 0. Gaia was not computed for this model.

## 3. Light terms (look.py, c34b.py, light.py)

- chi2 minus kinchi2: 259.3 without a black hole, 298.9 / 322.4 / 364.0 with 1 / 2 / 3e4. Second start grid: +58 / +80 for 2 / 3e4. 40" core: +86 / +99. So one grid is uncertain by ~25.
- Rebuilt from weights and orbits: 244 and 345 sit in the angular cells outside 15", as (12) says; the shells give < 0.1.
- **These are tiny misfits.** There are 9,202 such cells with an error of about 2.2% (1% and 2% of the shell mean, in quadrature). 244 means an rms error of 0.36%, 345 means 0.43%.
  So both models keep the density, far better than the star counts are known. The 105 is not evidence from the sky; it is a numerical cost set by the chosen errors.
- To first order, errors x 2 would remove 3/4 of it (~79 of the 238 by which 3e4 is worse in kinematics + light). How D reacts needs the refits of (12).
- Not settled: how low the light chi2 can go in each library. My bounds (<= 113 without, <= 194 with 3e4) come from runs that had not converged.

## 4. Edge bins (c34b.py)

- The mismatch is in the code: the solver zeroes the first and last velocity bin of each 1D set, `full_terms.py` does not.
- Edge bins zeroed or kept, same weights: MUSE changes by 0.0000 (a5_lib35:0, M/L 2.2), 0.0000 (35:1, 2.3), 0.0009 (38:2, 2.3 + 3e4), 0.0006 (33:7, 2.4 + 3e4); RVS by 0.0000 in all.
  Reason: almost no model star is that fast (mean edge mass <= 4e-7). My first estimate (<= 5) was far too high. Gemini's worry can be closed.

## 5. The 60" core and the null (`r2_read_real.log`, `r3_read_real.log`)

- Accepted statistic, all data. Null: +17.8 / **+9.3** / +55.9 / +183.8 at M/L 2.30 / 2.35 / 2.40 / 2.45, bracketed. 60" core: **+21.5** / +132.3 / +324.4 / +913.8 at 2.45 / 2.50 / 2.55 / 2.65.
- Same library size, start grid and seed in all of these (33 x 23 x 20, seed 4243). The old 71 = 10728.9 - 10658.3 is also right.
- **The core's lowest value is the end of its scan, on a steep slope.** Its M/L 2.35 library exists (a5_lib14:3) but was never refitted. A parabola puts the minimum near M/L 2.41
  at about -9, i.e. *below* the null. The same parabola fails by ~60 for the null, so this is only a hint. (05) mentions the open end but still calls the 71 reversed.
- At R < 30" the 60" core is worse: D 16.1 / 20.2 against 4.9 / 6.2 for the null.
