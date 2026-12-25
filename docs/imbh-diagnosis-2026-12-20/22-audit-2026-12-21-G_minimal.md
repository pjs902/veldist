# 22-G. Audit: the simplest defensible Paper 1 (2026-12-21)

[R] = recomputed here; [D] = taken from a doc.

**Answer.** The bulk data measure one central number, the dark mass inside ~10", not M_BH. The fast stars require a compact mass. Recommended: a small near-axisymmetric grid with two dark brackets, plus the fast-star term. This departs from "free p", so **the user must approve it**.

## Findings, most consequential first

**1. "The central per-star likelihood is the flagship M_BH measurement" (TASKS.md:6): wrong.**
- Minimum central -2lnL for inner dark mass x0 / x0.5 / x1: 55969.4 at 18k, 55971.8 at 10k, 55970.2 at ~0 Msun [R, cubic through 4 masses, `hybrid/results/qa_test2_table.txt`]. Point and extended mass trade one for one.
- Forcing the Häberle stars to be members excludes M_BH = 100 only because no orbit reaches A or C: the escape argument again.
- Effect: remove the flagship; no further test.

**2. "cut18.5 favours the IMBH by 31.6": unsupported.**
- Without 022_002 it is +29.0 [R].
- Wide re-solve (25 of 160 done when read): 018_004, M_BH = 8.1e3, is only 3.1 behind it. Both have larger u-p than most, so viewing angle may drive the ranking.
- Effect: quote no contrast. Test: finish that job; compare at matched viewing angle.

**3. "The pipeline cannot recover an injected IMBH": partly right, numbers wrong.**
- The +44 / +63 in doc 12 include real, unmocked Gaia and RVS. Mocked data alone give +13.8 / +31.3 for IMBH truth and +84.7 / +86.9 for no-IMBH truth [R, `compare_t4.json`].
- chi2 carries information, but its zero point is biased against the IMBH, so raw Delta chi2 gives no error bar. Test: run 3.

**4. "The bulk gives M_BH < 6e4" (doc 08): unsupported.**
- The HQ Jeans fits behind it have stellar M/L = 0.0 at every M_BH [R, `fc_truth.json`]. The qa fits have chi2 ~78 for 22 points.
- Test: refit with M/L in 2.1-3.4 (minutes).

**5. "The fast stars need an IMBH": holds as compact mass, not as a point.**
- 99% floors: 2.1e4 (cored), 1.6e4 (CMC) [R]. Without A and C: 1.1e4 and 0.36e4, so the CMC floor rests on those two stars.
- A dark cluster of Plummer radius 1" (0.027 pc) fits within 0.8 in -2lnL of a point, but needs 3.3-4.0e4 Msun. At 2" it needs 6-7e4 [R, uniform DF].
- The no-IMBH exclusions (Delta 1188-6718) contain ~1300-per-star jumps from a numerical floor. Quote the mass floor, not Delta.

**6. "The triaxial point-mass penalty is an artefact" (+71 against -3): holds for one frozen pair.**
- At 3e4 the axisymmetric penalty is larger (+235 against +190), and the frozen axisymmetric reference is itself 272 worse than the triaxial one [R]. So axisymmetry is not yet shown to fit. Test: run 1.

## Options

| | A. Grid v5 | **B. Small grid** | C. Global potential + central per-star |
|---|---|---|---|
| Free | 7 parameters, 3-4 dark families | q, M/L, dark mass; M_BH on 5 rungs; 2 families | central orbit weights |
| Main assumption | GP resolves viewing-angle roughness (115-152 per ~1 deg) | near-axisymmetry; dark shapes bracket truth | bad-star rates transfer to the core |
| Core-hours | ~5,100 for two families; ~7,000 with C [D] | ~1,000 | potential + ~2-4 h per 16 solves |
| Pages (guess) | 25+ | 10-12 | 15-18 |
| Can conclude | same mass degeneracy, more detail | global model; M(<10"); M_BH range per bracket | central mass only (finding 1) |

## Recommendation: B

If the bulk stays degenerate, the paper's claim is: "The bulk fixes the central dark mass; the fast stars require at least X inside ~1 arcsec; together they allow M_BH = X-Y, depending on the remnant profile."

**Runs (at most 5):**
1. Cored family, near-axisymmetric, cut18.5, one refit MGE: 5 rungs (0, 1, 2, 3, 4.5e4) x 12 = 60 models, ~390 core-h.
2. The same for CMC, ~390.
3. Mocks with **all** datasets mocked, truths 0 and 2e4, re-solve the best 40: ~80 plus veldist fits.
4. Geometry: 10 best models at two triaxial viewing angles, ~130.
5. Fast-star term in the run 1-2 potentials: minutes.

**Stopping rule, fixed now.**
- After run 1: if the best axisymmetric model is worse than the best triaxial cut18.5 model by more than 100 (the viewing-angle roughness), use one fixed triaxial angle for run 2 and repeat run 1 there instead of run 4. No free-p grid.
- After run 3: if the mocks do not separate 0 from 2e4, report M(<10") and the fast-star floor only.
- After run 5: write.

## Ingredients

| Ingredient | Verdict | Evidence |
|---|---|---|
| veldist histograms, chi2 | KEEP | reproduces raw sigma to <0.2 km/s [D] |
| F814W < 18.5 | KEEP, one paragraph | matches Gaia (-0.1 +- 0.9%); all-magnitude +2.5% [D] |
| Bright-tracer MGE | CUT | segregation 2-8% [D] |
| MGE refit with SEA sources | KEEP, one version | inner mass +15-26% [R]; user decision |
| Free p | REPLACE by run 4 | finding 6 |
| Free dark radius | CUT | fixing it: M_BH 244 against 238 [D] |
| pf-limepy families | CUT | CMC and cored bracket them [D] |
| Per-shell temperatures | CUT | two mock draws; run 3 replaces them |
| Regulariser scan | ONE LINE | 70.6-70.9 for lambda 0-5 [D] |
| Core-tail pack, hybrid | CUT | finding 1 |
| GP and pocoMC | REPLACE by profile over rungs | 3 free parameters |
| Accelerations | ONE LINE | change -2lnL by <=1 [D] |

## Not checked

Hybrid convergence (most solves stopped at gap 0.05-0.12, limit 0.05); veldist fits; MGE refit code; D3 (running); fast-star membership; anisotropic DFs. Twelve models per rung is a guess.
