# 26. Independent audit of the night of 2026-12-23/24: summary

Thirteen fresh agents (01-13) and two Gemini reviews attacked the work; four more agents (check-A to check-D) tried to refute the serious findings with their own code.
Status words: *confirmed* = reproduced by the main session or a second-round check; *claimed* = one report only, or reasoned. 04-solver-noise came in last; its points are marked (04).
D = extra misfit (-2 ln L) of the HST stars at R < 30" against the best model without a black hole. All rescoring used fixed orbit weights: no refit was made in the audit.

## Answer

1. **The code is sound.** Three independent scorers reproduce D (to 0.1-1.5), one independent orbit code reproduces the orbit histograms, all 122 library models hold what the docs say, all refits are certified. No bug overturns a result.
2. **The wording was too strong.** "3e4 excluded, 2e4 close to excluded" holds only for the shapes tried, one M/L per shape, fixed cluster shape, and stars F814W < 19.5.
3. **What stands:** ~1.5-3e4 Msun of dark mass inside 20" (0.5 pc); no black hole detected in the binned stars; 3.9e4 with compact remnants and CMC + 4.9e4 excluded; the fast stars need compact mass, best 1-3e4.
4. **What does not stand:** "2e4 close to excluded"; "the core has the CMC shape" (1.5 sigma); "the dark mass must be spread out"; "~50% that one fast star is a stray"; "the 60" core beats the null by 71".

Best present reading (check-B: raw motions, density smooth inside the velocity cells; ranges over two smoothing rules and both prior centres; star noise on 3e4 is +-6 and +-9):

| black hole | F814W < 18.5 (Paper 1) | F814W < 19.5 |
|---|---|---|
| 1e4 | 0-2 | 3-7 |
| 2e4 | 2-3 | 11-15 |
| 3e4 | 15-17 | 28-34 |

## Confirmed faults

| # | fault | size | fix |
|---|---|---|---|
| 1 | Black hole models also carry far more dark mass inside 20" (4.3e4 for 2e4, against 2.7e4), and the "null" holds a 1.63e4 lump of 5" (0.13 pc). R2-9 tested extra mass, not a black hole against remnants (03, 06, 09, 10, Gemini A) | decides the verdict | test R3-1 |
| 2 | Only F814W < 19.5 was quoted; the baseline < 18.5 allows 2e4 | 10 in D | corrected in docs 23, 25 |
| 3 | D quoted without star noise | 5-9 | print bootstrap error |
| 4 | D depends on the list of models read together (11, Gemini B) | <= 1.6 | decide the row per star, not per list |
| 5 | Listed errors of the corrected motions ~1.4 times too small at R < 30" (noise shared by neighbours); raw motions are better there. Flat cells mishandle tiny errors | 1-3 real, up to 8 from the scorer | raw motions at R < 30", smooth density in cells |
| 6 | `equip_scan.stretch` widens too much (1.0237 for 1.018) | <= 1.7 | spline through the cumulative histogram |
| 7 | `real_scan.py read` mixes library sizes; its verdict lines drift (null 0.0 to 16.2) | wrong verdict lines | delete this reader |
| 8 | Light terms cost a black hole 40 / 63 / 105 for 1 / 2 / 3e4 although the density is kept to 0.4%: the price of errors we chose | effect on D unknown | test R3-4 |
| 9 | Pooled HST expansion point too hot | M/L +0.03-0.04 (old density), +0.003 (new) | compare all-radii misfit with the exact likelihood |
| 10 | `chance_fast.py` without colour cut and 3-sigma rule | strays 0.15, not 0.65; any unrelated 14%, star C 1% | corrected in doc 23; script to be fixed |
| 11 | Doc 23 claimed a 3e4 run in the wider profile that does not exist | text | corrected |

**Confirmed, cause unknown:** all models miss the HST widths in a smooth radial trend (~1% too fast at 30-60", 1.3-2.2% too slow at 100-300"; one scorer only). HST, Gaia, MUSE and RVS ask for different velocity scales (chi2 26-38 for 3); worst for MUSE beyond 200". D differences below ~10 should not be used until this is understood.

**From 04 (run by that auditor, not repeated):**
- The weight fits are the true optimum (four rebuilt without our solver, chi2 to 0.001). Unequal overfitting shifts D by at most 2-4.
- One start grid is not enough for a verdict: over 7 grids D(3e4) scatters by 3.4 and D(2e4) by 1.6; the 5/16 rule calls 3e4 "excluded" on 2 of 7. Rule from now on: mean of at least 3 start grids, limit passed by 2 standard errors.
- "All data" left out the mass terms. With them CMC + 3e4 is worse by 237, not 133; a contrast counts only if both agree. Smallest real differences: D ~7 on one grid (plus star noise), all data ~25 on the same grid, ~65 between grids.
- The gain of the new density (-135) stands, but comes from Gaia, MUSE, RVS and HST beyond 100"; HST at R < 30" gets worse by 11 (40" core).
- Null against the 60" core: 12 better in kinematics, 51 worse with the mass terms. Neither is preferred.

## Refuted or harmless

- Real fast stars lost by the quality cut: at most ~4 of 37 rejected look real; D changes by ~0 (few test stars at R < 30").
- eta clamp at 0: <= 0.7. Eta prior, floors, velocity range, membership cut, centre shift: do not decide 3e4.
- 1% freedom of the velocity scale for the core alone: not justified; 0.2-0.3% lowers D by 1-3.
- Edge bins of MUSE and RVS: <= 0.001 in chi2.
- "The lump binds the fast stars": no, escape speed 64 to 70 km/s, stars A and C move at 126 and 130.
- Frames, signs, normalisation, covariance formulas, solver certificates: attacked by several, none broken.

## Open: only new fits can decide

Weights are fitted at eta shift 0 but scored near -0.1 (raised by six reports). M/L rising inwards (13: the Jeans penalty for 3e4 goes from 12 to 0.6 between M/L 2.4 and 2.7). The 11" Gaussian of the bright tracer, not required by the counts (03). Cluster shape fixed at the edge of its range. Limits 5 and 16 calibrated only for fixed weights (four refitted mocks scatter by 7). ~107 refits of one data set with the profile changed after each failure.

## Fast stars (check-D)

-2 ln L with stray stars, depth and centre free, 40" core: 62 / 22 / 9 / 6 / 1 / 0 / 0 / 1 / 1 / 2 for M_BH 0 / 0.5 / 1 / 1.5 / 2 / 2.5 / 3 / 4 / 5 / 6e4 (CMC shape: 38 / 13 / 9 / 5 / 2 / 1 / 1 / 1 / 2 / 3). Minimum masses with unknown depth: 1.6e4 (Goold+26 centre), 2.3e4 (HB26), 3.3e4 (AvdM10); centre free ~2e4. The AvdM10 value rests on one radial velocity of star C (0.9e4 without C).

## Round 3 (limits go into doc 25 before each run)

1. **R3-1, equal mass:** the lump replaced by a 1.63e4 black hole; wider cores with 1.5, 2, 3e4 and the same mass inside 20" and 100"; M/L scanned.
2. **R3-2, radial trend** of models against plain HST dispersions; then an M/L gradient inside 100" (+10%, +20%).
3. **R3-3, eta:** four refits with the weights fitted at shift -0.10.
4. **R3-4, light and mass errors** x2 and x0.5 for 0 and 3e4 (12 and 04).
5. **R3-5, tracer** without the 11" Gaussian.
6. **R3-6, calibration:** refitted mocks (20 or more), judged with the same reading rule.
7. **R3-7, shape:** tuned axisymmetric twins of the key models.
8. **R3-8, joint curve** of binned and fast stars.

Before R3-1 the scorer is fixed (faults 3-7) and the old numbers are read once with both versions.

## Simplifications (nobody found a loss of accuracy)

One scorer that returns values per star; one stray-star floor and one prior centre in the headline; one refit mode and one terms file with a hash of its inputs; six files instead of ~40 scripts (~400 of ~4,000 lines are in use); finished tests deleted first, after a tag. DYNAMITE: ~70,000 added lines, 8,000-10,000 estimated as enough (claimed); library and weight reuse must check all inputs before any grid. Jeans models first, orbit models as the check (13).

## For the user

- Paper 1 text: the refits use the star rows; the veldist histogram only sets the point of expansion (13: `sample701.tex:124-125`, `502-506` say otherwise). Keep this statistic and describe it so, or go back to the histograms?
- Deletions awaiting a yes: ~971 GB of duplicate caches in refit folders (12), 15 GB in `tmp/audit26/check-C-fit/tree`.
