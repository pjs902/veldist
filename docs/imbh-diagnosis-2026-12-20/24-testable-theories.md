# 24. Testable theories, predictions and limits

Rule: a test runs only if its result can kill a theory. The prediction and the limit are committed before the result is read. Limits are not
moved afterwards. A result between the limits counts as "undecided" and names the next test.

Delta = chi2(IMBH model) - chi2(null model), kinematic, weights refitted, fixed pair (3.9e4 and 165 Msun). gap = mean Delta(null true) -
mean Delta(IMBH true); offset = midpoint, 0 if unbiased. **Expected noise:** for a correct chi2, sd(Delta) = 2 sqrt(|mean Delta|), i.e. ~21 per mock at
|Delta| ~ 115, so ~11 on the offset of four mocks. Limits below use this.

## A. Is the method right?

| # | theory | prediction if true | killed if | then |
|---|---|---|---|---|
| A1 | The offset (+57) comes from mocks that mix model kinematics with real masses | own-mass mocks: offset within +-20; noise-free, the true model reaches total chi2 < 10; the mass terms stop favouring the null in the IMBH mocks | offset > +37, or the truth cannot fit its own noise-free mock | true: statistic accepted. Killed: test A2, A4 for the cause |
| A2 | The Gaussian form of the statistic adds part of the offset | Poisson bins, refitted: offset at least 10 lower than the full covariance, gap not smaller by > 10% | offset changes by < 10 | true: use Poisson. Killed: keep veldist + full covariance (simpler) |
| A3 | Delta scatters only by star noise | sd over 10 seeds per truth 12-35 | outside that range | killed: error bars must come from mocks, not from chi2 |
| A4 | Orbit-library noise is unimportant | sd(Delta) over 5 library seeds < 10 | sd > 20 | killed: every Delta needs several libraries |

Already killed: "the orbit-weight prior causes the offset" (Delta moves by < 1 over a factor 10^4 in strength, one mock, total chi2).

## B. Can the data answer the question?

| # | theory | prediction if true | killed if | then |
|---|---|---|---|---|
| B1 | F814W < 18.5 stars can separate 3.9e4 from 0 | |mean Delta| / sd >= 3, i.e. gap >= 72 | gap < 32 (2 sigma); scaling the noise-free runs gives ~41 | killed: all stars carry the M_BH result, bright stars are the check |
| B2 | The grid recovers M_BH when the truth is not a grid model | mocks at 0 and 2e4: truth inside the 68% range in >= 5 of 8, and the two sets do not overlap | truth outside the 95% range in >= 3 of 8, or full overlap | killed: report M(<10") and the fast-star limit only |

## C. What is in the centre of omega Cen?

| # | theory | prediction if true | killed if |
|---|---|---|---|
| C1 | The bright-sample preference for M_BH 2.2-2.5e4 is really a preference for low M/L | new models at M/L 2.30-2.35 with M_BH < 1e3 come within 20 of kinematic chi2 4904 | the best of them is > 60 worse |
| C2 | Missing stars inside 100" (new density, +26%) stand in for dark mass | with the new density Delta moves towards the null by >= 20, and most of the 20 models fit no worse (within 20) | Delta moves by < 10, or > half the models fit worse by > 50 after the M/L rescaling |
| C3 | The dark mass is a point | same enclosed mass at 10": point beats the extended profile by >= 20 on real data, with the accepted statistic | extended beats point by >= 20 |
| C4 | The fast stars need a compact mass whatever the profile | the minimum mass stays > 5e3 in every model within 20 of the best | any such model binds all seven with no compact mass |

C1-C4 use real data and are read only after A1 and A2 are settled.

## Order

A1 (running) -> A2 -> A3 and B1 -> A4, C1, C2 (new libraries) -> B2 -> C3, C4 on real data.

## Results

- **A1, first limit (2026-12-22): passed.** Noise-free IMBH mock with its own masses: the true model reaches chi2 0.24 (kinematic 0.17, mass 0.07). The null model
  is worse by 103.5 (kinematic) and 165.9 (mass); before, with the real masses, the mass terms favoured the null by 65. Noisy mocks still running.
- A2 design check (fixed weights, before the refits): 1% flat background keeps empty cells finite. Accepted if gap and offset stay within 10% of the gap
  and 10 of the offset of the pure Poisson form (314 / +2).

(added below as they come, with date and verdict)
