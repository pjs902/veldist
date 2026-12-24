# 26-07. Audit of the star data behind D (2026-12-24)

Scripts and outputs: `$N/tmp/audit26/07-data/src/a1.py ... a6.py` (node 12, 4 threads). They use the own-code rows, widening and floors, but a separate scorer that keeps every star.
It repeats the logged R2-9 values to <= 0.2 (e.g. CMC + 2e4: +24.9 / +22.2, log +25.0 / +22.5).
All D below: F814W < 19.5, floor 3e-3, prior centre 0 / -0.075, relative to "CMC shape, no black hole, M/L 2.3" on the first start grid, **orbit weights fixed** (no refit), unless stated.

## 1. Verdict

The stars in D are the ones the docs describe, in the right frame, and with F814W < 19.5 no data choice I tried on the full sample brings a 3e4 black hole back (D stays >= 17).
The finer statements are weaker than written: the choice of HST proper motion (locally corrected or not), a 1% velocity scale and plain star noise each move D by 5-11, as much as the limits 5 and 16 are meant to resolve.
So "3e4 is excluded for these model families" survives for F814W < 19.5 (for the Paper 1 cut < 18.5 it does not survive raw proper motions, F2); "1e4 undecided", "2e4 close to excluded" and "the centre prefers the CMC shape to the 40 arcsec core" depend on data choices that were never varied.

## 2. Findings, worst first

**F1. Star noise is missing from the shape verdicts (R2-8 c, R2-9 b). Weakens a conclusion. Confidence high on the numbers.**
- Attacked: doc 25, R2-8 "PASSED, it is the shape of the dark core" and R2-9 (b) "not orbit noise". Both compare two non-nested models with a limit of 5 or 8. The second start grid repeats the orbits, not the stars: the same 5363 stars are used.
- Evidence (a5.py, 300 bootstrap samples of the stars, eta refitted): standard deviation of D

| model | 1e4 (CMC) | 2e4 (CMC) | 3e4 (CMC) | 40", none | 40" + 2e4 | 40" + 3e4 |
|---|---|---|---|---|---|---|
| D, centre 0 | 8.8 | 24.9 | 38.9 | 9.5 | 15.9 | 32.3 |
| star noise | 4.7 | 6.8 | 9.1 | 6.3 | 6.0 | 8.2 |

- "CMC shape better than 40 arcsec core" is 9.5 +- 6.3 (1.5 sigma) and 11.1 +- 6.9. By radius it is not one signal: +13.5 from the 743 stars at R < 10", **-7.5** at 10-20", +1.6 beyond (second grid: +15.5, -7.0, -2.9).
- Caveat: a likelihood difference of 10 is still sizeable evidence if one of the two models is exactly true. It is not a robust statement about shape when neither is.
- Effect: "the centre wants 2.7e4 Msun inside 20 arcsec, spread out" should be quoted as a ~1.5 sigma preference. The 3e4 exclusion is ~4 sigma and stands.
- Fix: print the bootstrap error next to every D. For shape claims require D > 2 of these errors.

**F2. D depends on which HST proper motions are used; never tested. Weakens a conclusion. Confidence high that it matters, medium on which is right.**
- Attacked: `build_t3_pack.py`, `load_hst_stars`: `pmra_corrected`, `pmra_corrected_err`. The local correction subtracts the mean motion of 150 neighbours. The listed error (median 1.65 km/s, against 0.20 raw) is almost entirely the noise of that mean.
- Three facts at R < 30" (a4.py, a5.py):
  - The correction scatters by 2.09 / 2.30 km/s per axis, more than its listed error 1.65 / 1.60 (part of it, 0.85 / 0.65, is rotation that is added back later).
  - Its covariance with the raw motions is +0.4 / -0.2 (km/s)^2, i.e. none. If it removed a real error it would be negative. Here it mainly adds noise.
  - The noise is shared by neighbours: correlation 0.34-0.39 within 1", 0.18-0.26 at 4-7", zero beyond 12". D treats it as independent. Aperture means scatter too little: chi2 25.7 for 48 (raw: 39.6).
- D with raw motions and raw errors, same stars, same models (a6.py):

| model | production | raw motions |
|---|---|---|
| 1e4, best shape | +6.1 / +3.9 | **+1.1 / -1.3** |
| 2e4, best shape (40") | +15.9 / +14.1 | **+10.0 / +8.0** |
| 3e4, best shape (40") | +32.5 / +29.8 | +22.7 / +19.5 |
| 40" core, no black hole | +9.6 / +11.1 | **+21.0 / +22.6** |

- By the rules of R2-9, 1e4 becomes "allowed" and 2e4 moves away from "excluded"; 3e4 stays excluded. **Inside the 40" family the sign flips:** 2e4 against none is +6 with corrected motions and -11 with raw ones (in favour of the black hole). R2-6 and R2-7 rest on that comparison.
- Size check: raw motions plus fresh independent noise of 1.65 km/s (8 draws) scatter D by 2.2-3.9 and move the mean by 3-8. So part of the shift is the noise draw, and part is how the rows treat errors much smaller than a 7.2 km/s cell. I cannot separate the two fully.
- **With the Paper 1 cut F814W < 18.5, 3e4 is no longer excluded:** best shape +13.3 / +11.7 with raw motions (production +19.1 / +17.9; limit 16), 2e4 +3.0 / +1.8. So "3e4 only just excluded" in doc 23 depends on the choice of proper motion.
- In mass: D rises by ~1.3-1.6 per 1e3 Msun between 2e4 and 3e4. The mass where D = 16 moves from ~2.0e4 to ~2.5e4.
- Decisive test: refit the 9 models of the first grid with raw motions + raw errors, in terms and in scorer. *Pass* (choice harmless): every D changes by <= 4. *Killed:* 2e4 against none changes by >= 8 in the 40" family. If killed, quote both and take the difference as a systematic error.

**F3. A 1% velocity scale moves the 2e4 limit by about 5. Weakens a conclusion. Confidence medium (models not rebuilt).**
- Attacked: fixed distance 5.494 kpc (`rebuild_hst_pm_gg.py` through KMS_PER_MASYR; doc 22-B quotes 1.1% error).
- Evidence (a4.py g1b), speeds x 0.99 / 1.01, centre 0: 2e4 best shape 21.4 / 11.2 (production 15.9), 3e4 41.6 / 24.4, 1e4 (CMC) 12.4 / 5.8. A free M/L will absorb part of this in a refit, and distance also changes the lengths in the models.
- Effect: +-3e3 Msun on the limit. 3e4 stays excluded.
- Fix: one refit pair at distance 5.43 kpc. *Pass:* D(2e4) - D(0) changes by <= 4.

**F4. The orbit weights are fitted with a faint-star effect that the scorer then rejects. Size unknown; probably a few units of D. Confidence high on the fact.**
- Attacked: `resolve_linked.py:343`, `Terms("real").solver_terms(0.0)`: weights are solved at eta_0 (0.12 at 30", 0.15 at 10"). The scorer then finds shifts of -0.07 to -0.15, i.e. eta ~0.03 or less.
- So the refit was told that the 2827 stars at F814W 18.5-19.5 are ~1% hotter than the scorer says (reasoned from a mass ratio of ~0.88, not run). That makes the core of every refitted model slightly too cold, by a similar but not equal amount per model.
- The code already has the second step (mode eta2: refit at the fitted shift), but only for the mocks.
- Test: refit CMC 0 / 2e4 and 40" 0 / 2e4 with the terms at d = -0.10. *Pass:* D differences change by <= 3. *Killed:* >= 6.

**F5. The black-hole limit does not come from the stars near the black hole. Interpretation. Confidence high.**
- At R < 10" (743 stars) D is -0.3 (1e4), +0.6 (2e4, 40") and +7.7 (3e4, 40"). With raw motions: -3.7, -2.8, +5.9.
- At 10-20" the same three have +7.1, +9.8, +19.1, and beyond 20" +4.0, +8.4, +11.0.
- The exclusion is mostly "too much mass inside 10-30 arcsec", because the libraries hold the mass inside 100" fixed, not inside 20" (3e4 models have 4.0-5.1e4 inside 20", the null 2.7e4). A 3e4 black hole with the remnants reduced to keep 2.7e4 inside 20" is **not** in the R2-9 set.
- Fix: say "excluded for remnant profiles with fixed mass inside 100 arcsec", or add that model. *Pass:* D >= 16.

**F6. The prior on eta is centred with the same stars. Small.**
- The centre -0.075 comes from doc 20's inner annuli, which contain the stars scored here. With a flat prior: 1e4 +5.7, 2e4 +11.9 (40"), 3e4 +27.3 (40"), 40" core +11.4.
- With a free eta the 3e4 models want a shift of -0.27, which means eta = 0 (clipped). That disagrees with the measured 0.04-0.08, so eta is not hiding a black hole; it already works in the heavy models' favour.
- Fix: quote the flat-prior row beside the other two.

**F7. Labels. Cosmetic.**
- "5363 stars at R < 30 arcsec" are the stars of the 24 apertures whose *centres* lie inside 30". They reach R = 35.6", and only 5103 of them have R < 30". The row test (R1-1) used 5792 stars, a different set (all stars with R < 30").
- "No star faster than 62 km/s" is right (fastest 61.1), but only with the rotation added back; without it one star has 62.5.

## 3. Attacked and not broken

- **Same stars in fit and score.** All-magnitude counts per core aperture equal `nstarbin` of the pack exactly (10,145 stars). Fit and scorer both use `star_table`. No production star at R < 30" lacks F814W, so the "no magnitude" branch is never used there.
- **Frame.** Absolute -2 ln L of the null model: production 52097; minor axis flipped 52164; major axis flipped 52185; both 52230. The data choose our frame by 67 or more. Aperture centres agree with the star positions after the x flip (<= 0.7").
- **Bulk motion.** Mean velocity 0.12 / 0.16 +- 0.28 km/s. Removing it changes D by <= 0.6. Perspective terms at 30" are far smaller.
- **Speed-dependent selection.** I first suspected a hard cut at 61 km/s. There is none: the counts fall smoothly and the quality-only sample shows the same edge (0 stars at 63-80 km/s, 3 field stars above 160).
  - Pass fraction is flat to 50 km/s (0.77-0.81 for F814W < 18.5; 0.71-0.73 for 18.5-19.5). At 50-60 it is 0.79 and 0.65 (117 stars, 1.7 sigma low); at 60-70 it is 0/2 and 6/18.
  - A likelihood that ignores the tail, correctly normalised (cells below 45, 52, 58, 64 km/s): 3e4 best shape 18.7, 26.7, 24.2, 28.1; 2e4 11.6, 15.0, 13.4, 14.6. The verdicts do not rest on missing fast stars.
  - A looser sample that lets fast stars back in (chi2 < 5, raw error < 1 km/s, 6289 stars): 3e4 +35.4, 2e4 +16.0.
- **Tail of the models.** Observed / expected above 60 km/s: 7 / 5.9 (null), 7 / 9.2 (40" + 2e4), 7 / 12.3 (40" + 3e4). No model fails there.
- **Membership.** Without the colour and membership cut (5566 stars): every D changes by <= 1.6.
- **Crowding.** Clean stars only (neighbour flux < 0.05, 3776 stars): 3e4 +25.4, 2e4 +10.5. Blended third: same sign, less power. PSF quality > 0.998: change <= 2.6.
- **Error size.** Listed errors x 1.5 or x 2: D rises by 1-7 for black holes. Raw errors on corrected motions: 1e4 (CMC) falls to 1.7 / 0.3, 3e4 stays at 25.1 / 20.8.
- **Centre.** HB26 centre, and 1" in four directions: 2e4 best shape 14.5-18.9, 3e4 29.2-36.6. (Star positions moved, models not refitted.)
- **Magnitude groups.** < 17.5, 17.5-18.5 and 18.5-19.5 each disfavour 3e4 (40"): +7.2, +12.0, +15.3. The answer is not made by the faint group.
- **Fast stars.** None of A-G is in D: A, B, C, D, F, G are fainter than 19.5; E (19.28, 66.6 km/s) fails the quality flag. So they are not counted twice. The chance estimate of R1-10 (0.65 expected, ~1e-5) is consistent with a hand calculation, and the masses quoted from `r1_fast.log` match the log.

## 4. Simplifications without loss

| change | proof that nothing changed |
|---|---|
| One star loader. `equip_scan.main` repeats the body of `eta_groups.star_table`; call it | identical arrays |
| Keep one floor (3e-3). The two floors differ by <= 1.3 in D in the R2-9 logs, and "worst floor" always picked the second there bar 0.2 | R2-9 table unchanged to 1.3 |
| Drop the "no magnitude" special cases for prod stars | zero such stars at R < 30" (checked); assert it for all radii |
| Save the per-star -2 ln L once per read (star, model, eta shift). Bootstrap, radius, magnitude and quality splits are then sums, no new scripts | sum over stars = present D (done here, <= 0.2) |
| Leave membership out of the HST pack description as a "key" choice; it changes D by <= 1.6 | done here |

## 5. Not checked

- No refits: every variant scores existing weights, which were fitted to the production stars. This favours the production choice, so F2 and F3 may be larger or smaller after refitting.
- How oMEGACat makes the 150-star correction (from the paper), and whether the star itself is excluded. The data suggest it is excluded.
- Histograms outside 30", Gaia, MUSE and RVS errors, zero points and membership; binaries; the Gaia rotation add-back outside the core.
- The colour cut and the isochrone masses behind eta; `contamination_scan.py` rates (read only, not rerun).
- F1 and F2 only on the R2-9 models (new density); the older rounds were not rescored.
