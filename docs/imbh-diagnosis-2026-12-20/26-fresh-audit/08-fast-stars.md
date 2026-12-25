# 26-08: audit of the fast-star analysis (2026-12-24)

Scripts and outputs: `$N/tmp/audit26/08-fast-stars/` (`check.py` -> `out.txt`, `counts.py` -> `counts.txt`, `comb.py`). My own code, not `fast_star_bounds.py`. Papers read: Goold+26 (arXiv:2612.17784), HB26 (2612.05975), Haeberle+24 (2405.06015, "H24"). [RUN] = I ran it, [READ] = I read it in code or paper, [REASONED] = argument only.

## 1. Verdict

The minimum masses in doc 25 are computed correctly: I reproduce both published limits and all nine all-seven / without-C / without-A,C cells to within the spread expected from my simpler potential. What doc 23 makes of them is not sound: "one of the seven is a chance star with ~50% probability" uses a background about 5 to 8 times the published one, says nothing about star C (chance ~1% or less), and must not be used to set C aside. Properly combined (free centre, unknown depth, realistic background), the fast stars ask for ~2e4 Msun or more, not "1.2-1.3e4", and still reject "no compact mass" by about 40 in -2 ln L; doc 23 also does not say that the published 99% limits (2.1e4 and 3.2e4) collide with its own binned upper limit.

## 2. Findings, worst first

### F1. The "~50% chance star" is overestimated and is applied to the wrong star. Severity: breaks that argument; weakens the fast-star part of the answer. Confidence: high.
*Attacked:* `selection/chance_fast.py:12-20`; doc 25 R1-10 result; doc 23 line 10.
- The script says it uses the Haeberle cuts, but it leaves out their colour-magnitude cut, which H24 list among the selection criteria [READ]. It counts 52 stars at 10-30", 0.0207 per arcsec2. H24 give 0.0026 per arcsec2, i.e. 0.074 stars inside 3", and rule out two or more contaminants among their five at p = 0.0026 [READ].
- With a colour-magnitude cut and the uncorrected proper motions that H24 used [RUN]: 17 stars at 10-30" (0.0068); of these 8 are more than 3 sigma above 62 km/s (0.0032, close to the published value).

| sample, speed limit | R < 3" | 10-30" | expected < 3" | P(>= observed) | P(>= 1 chance star) |
|---|---|---|---|---|---|
| repo, > 62 | 7 / 228 | 52 / 18182 | 0.65 | 8.7e-6 | 0.48 |
| repo, raw PM, > 75 | 3 | 17 | 0.21 | 1.8e-3 | 0.19 |
| + CMD, raw PM, > 62 | 6 / 206 | 17 / 15462 | 0.23 | 4e-7 | 0.20 |
| + CMD, raw PM, > 75 | 2 | 7 | 0.09 | 6e-3 | 0.09 |
| + CMD, raw PM, > 90 | 2 (A, C) | 4 | 0.05 | 2.5e-3 | 0.05 |

- Even the 0.48 is the chance that *some* star of seven is a stray. For stars like A and C (> 90 km/s, R < 0.9") I expect 0.004-0.02 strays, and two are seen: about 1% or less for C [REASONED from the counts]. C's radial velocity lowers it further: Goold+26 state that only 3% of expected field stars have v_los > 148 km/s; C has 148.3.
- *Effect:* doc 25 concludes "a mass must not depend on a single one" and doc 23 offers 5.5e3 as the alternative. With a background term per star, AvdM10 centre, level 9, 40" core [RUN]: **7.4e3 at the repo rate, 2.6e4 at the published rate**. The rate decides, so the wrong one must not go into the planned likelihood.
- *Caveat:* my CMD cut (doc 01 `py6.py` boundaries) rejects B and D, which H24 place on the main sequence, so it is not an exact copy.
- *Smallest fix:* replace "~50%" by "0.07 (H24) to 0.65 expected, for all seven together" and give a per-star number. *Decisive test:* apply the exact H24 cuts out to 90"; pass if the density is 0.002-0.004 per arcsec2, kill my point if >= 0.01.

### F2. Doc 23 quotes the weakest possible reading ("the fast stars need 1.2-1.3e4") as if it were the need. Severity: weakens the "agreement". Confidence: high for the direction, medium for the numbers.
*Attacked:* doc 23 line 10; `faststar_size.py:17, 41`.
Three choices all push the same way:
1. every star at z = 0 (nobody is behind or in front of the centre);
2. the threshold -2 sum ln P = 9, which is a joint P = exp(-4.5) = 1.1%: a floor, not a best value. With the nominal speeds the same potentials give 1.5-1.6e4 at the Goold centre, 2.2-2.3e4 at HB26, 3.3-3.4e4 at AvdM10;
3. a centre chosen by Goold+26 *because* it minimises the mass.

[RUN], 40" core of 1.5e5, all seven, NIRSpec velocities, level 9:

| | AvdM10 | HB26 | Goold+26 |
|---|---|---|---|
| z = 0 (as in the doc) | 2.9e4 | 2.0e4 | 1.3e4 |
| depth integrated, density r^-1.75 | 3.2e4 | 2.3e4 | 1.6e4 |

Centre free with a Gaussian prior around AvdM10, -2 ln L above its minimum [RUN]:

| case (centre sigma 1") | <= 1e3 | 1e4 | 2e4 | 3e4 | 5e4 | reaches 9 at |
|---|---|---|---|---|---|---|
| z = 0, 0.074 strays | 41 | 15 | 7.6 | 4.2 | 1.6 | 1.8e4 |
| depth, 0.074 strays | 44 | 19 | 12 | 7.7 | 4.2 | 2.6e4 |
| depth, 0.65 strays | 25 | 12 | 8.9 | 6.5 | 3.7 | 2.0e4 |
| depth, 0.074 strays, no radial velocities | 43 | 14 | 6.6 | 4.2 | 2.1 | 1.6e4 |

The bound indicator has no upper limit and no selection term, so only the rise towards low mass may be used (doc 10 says this correctly). Doc 10's own better likelihood with the NIRSpec velocities gives 99% > 1.75e4, median 3.7e4 [2.5, 5.9] (`validation.json`, `rec_vlos_goold_nirspec` [READ]). Doc 23 does not use it.
- *Effect:* together with the binned D in doc 23 (2e4: +2.3 to +5.6; 3e4: +13 to +18; not checked by me), the sum is lowest near 2e4 and beats "no compact mass" by about 26-31 at the published stray rate and 11-15 at 0.65. That is an illustration, not a result, but it is the opposite emphasis from "no black hole is detected".
- *Smallest fix:* one curve (centre and depth integrated, stray term) added to the binned D at each mass, instead of three centres. *Pass:* a mass exists where both rise by <= 4 from their own minimum. *Kill of the joint model:* every mass has a rise >= 9 in one of them.

### F3. The published limits are not confronted with the binned limit. Severity: weakens Paper 1 if left out. Confidence: high.
*Attacked:* doc 23 answer section (HB26 appears only as a centre and in the paper outline).
- H24: 99% > 2.11e4 (velocities, accelerations, cluster escape speed 62). HB26: 99% > 3.2e4, median 4.5e4 (stars bound to the black hole alone); 3.3e4 at our distance [READ]. Doc 23 calls 3e4 "excluded or nearly so" and 2e4 "the most this model allows".
- The label "(HB26) 1.8-1.9e4" invites the reader to take this as HB26's limit. It is our weaker criterion at their centre.
- HB26 explain the difference themselves: the criterion "bound to the hole" against "bound to hole + cluster" changes the limit by 1.4-1.9 [READ]. Doc 15 estimated the shift (99% floor -37 to -52%), so the material is there.
- *Fix:* one sentence with the published limits, the criterion, and the doc 15 shift.

### F4. "The value rests on star C" is true at one centre only, and there it rests on one spectrum. Severity: weakens. Confidence: high.
[RUN], all seven / without C, null-to-IMBH backgrounds: AvdM10 2.7-2.8e4 / 5.6-6.3e3; HB26 1.9e4 / 1.3-1.4e4; Goold 1.2-1.3e4 / 1.1-1.2e4. At the last two, A carries as much as C.
- At AvdM10, all seven stars *without radial velocities* need only 1.0-1.2e4. The step to 2.7e4 is C's v_los = -84.7 +- 5.4 km/s, a single-epoch measurement; Goold+26 warn about outliers and tight binaries for such data [READ]. So the weak point is the spectrum, not C's membership.
- *Decisive test:* a second NIRSpec epoch, or the three 4-dither subcubes, for C. Pass if within 15 km/s.
- The tension at AvdM10 is a fixed-centre statement. H24 quote +-1" for that centre [READ]; the minimum-mass centre is 0.55" away. With the centre free there is no tension of the kind doc 23 describes; the pressure comes from F2 instead.

### F5. The R1-10 test answers a different question from the one written down. Severity: cosmetic for the verdict (still passes its limit of 0.03), but do not print 9e-6. Confidence: high.
- It compares the centre with 10-30", so it tests "same speed distribution at both radii", not "strays only". Part of the 52 are ordinary cluster stars: in our potentials the central escape speed is 66-72 km/s (repo code 68.3 and 72.4 [RUN]), above the 62 km/s cut.
- For the same reason B, E and G need no black hole one by one, and F only ~1.5e3 (level 9). The evidence for a compact mass is A, C, D (and K).
- The cut (62 km/s, 3") was chosen by H24 on these same stars, so p is after the fact. Above the escape speed (> 75 km/s) p is 2e-3 to 6e-3. Quote that.

### F6. Five published fast stars are left out without a stated reason. Severity: cosmetic at level 9, matters for "without C". Confidence: high.
`faststar_size.py:7` only says H-L "are not used". Star K (v3D = 95 km/s) is one of the three stars that set the Goold+26 limit [READ].
- With all twelve, AvdM10 without C rises from 5.6-6.5e3 to 7.2-9.3e3 [RUN].
- With the Goold method (nominal speeds, best centre) dropping C changes nothing: 1.65e4 with and without [RUN]. Doc 23 should not suggest that the limit falls to 5.5e3 in general.

### F7. Small points (cosmetic)
- A-E use corrected proper motions, F and G the H24 values; positions differ from H24 by up to 0.05" (A: 0.21" against 0.26"). Effect on a limit: a few per cent.
- Star E: MUSE +28.9 +- 2.7, NIRSpec +5.8 +- 6.8. No effect on any limit here.
- Doc 24 "a black hole at least ~2.7e4" is an "if all bound, at z = 0, at AvdM10" statement; it carries the condition there, doc 23 does not.

## 3. Attacked and not broken

- **Published limits reproduced** [RUN]: H24 five stars, 2D: 8.1e3 at 0.41" from AvdM10 (published ~8.2e3, 0.3"). Goold+26 ten stars, 3D: 1.654e4 at (-0.36, +0.41)" (published 1.66e4 at (-0.372, +0.408)").
- **Repo masses reproduced** with an independent potential and probability integral: 2.7-2.8e4 / 1.9e4 / 1.2-1.3e4 against 2.6-2.8 / 1.8-1.9 / 1.2-1.3e4 in `logs/r1_fast.log`. My potential is 1.5 km/s shallower (spherical), which explains the few per cent (up to ~25% for the small masses left without A and C).
- **Units and distance:** 5.43 to 5.494 kpc scaling of the speeds (x1.0118), 4.74047, arcsec to pc and G are right. The mass changes by < 4%.
- **Systemic velocity** 232.99 km/s subtracted, sign irrelevant. **Tidal truncation** changes the escape speed by only ~3 km/s.
- **Centre labels** after the 2026-12-24 correction are right: HB26 is (+0.05, +0.44)", Goold+26 (-0.372, +0.408)".
- **The 40" core of the latest tests** has a central escape speed of 66 km/s; the limits move by < 10%. The old backgrounds are good enough.
- **`chance_fast.py` arithmetic** (negative binomial, larger of two scalings) is right; the run repeats exactly.

## 4. Simplifications

1. Replace the table of 3 centres x 4 star sets x 5 sizes in the paper by M_min = R (v^2 - v_esc,cl^2) / 2G per star plus one centre-marginal curve. Check: the formula at the Goold centre gives 1.5-1.6e4 with our potentials and 1.65e4 with 62 km/s.
2. `main` and `swap` in `faststar_size.py` repeat the data loading, the escape speed and the mass search. One function `m_min(v2_background, r, a, stars)` does both. Check: `r1_fast.log` and `a12pre_n13.log` identical line by line.
3. The escape speed of the cluster is flat to 0.5 km/s inside 3": one number per potential replaces the triaxial MGE call for the fast stars. Check: M_min changes by < 2%.
4. Two fast-star likelihoods exist (`fast_star_bounds.py` indicator, `fast_star_lik.py` with depth, centre and selection). Keep the second for any mass, the first formula for the floor only.
5. `chance_fast.py` tests 5 radii x 3 cuts; one radius, two speed limits (62 and 75) and the published cuts are enough.

## 5. Not checked

- The twelve-star version of the centre-free curve (stopped at the 5 minute limit).
- The binned D values quoted in F2 (other auditors); the stray-star term above uses a flat floor per star, not a proper field velocity density. A proper density is lower at these speeds, so it would make strays less likely [REASONED].
- Dependence on the assumed depth profile beyond r^-1.75, anisotropy, binaries, mass segregation of the tracers.
- A12 rival clusters and B13 evaporation times; the accelerations (doc 10 says they add <= 1, HB26 agree that they matter little).
- The NIRSpec spectra themselves.
