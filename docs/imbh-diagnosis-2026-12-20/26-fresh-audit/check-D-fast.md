# 26 / check D: the fast stars, second check (2026-12-24)
My own code: `$N/tmp/audit26/check-D-fast/` (fast.py, run1b, run2, run3, run4; logs beside them).
Papers, relevant sections read in the PDFs: Haeberle+24 (arXiv 2405.06015 v3, "H24"), Henault-Brunet+26 (2612.05975, "HB26"), Goold+26 (2612.17784, "G26"). Labels: [run] my number, [paper] read in the paper, [argued] reasoning only.
## Rulings
| claim | ruling | my number | effect |
|---|---|---|---|
| 1. ~50% chance that one of the seven is unrelated is wrong | CONFIRMED (but 0.0026 is not our rate either) | 0.0052 +- 0.0014 per arcsec2 for our selection: 0.15 expected, 14%; with each star's own speed and position 2% | "~50%" goes; no reason to set star C aside |
| 2. depth raises the minimum masses to 1.6 / 2.3 / 3.2e4 | CONFIRMED for that depth law only | 1.63 / 2.32 / 3.29e4; other depth laws 1.6-2.2 / 2.3-2.7 / 3.3-3.6e4 | +10 to +20% on z = 0, or more; centre free: ~2.0e4 |
| 3. published limits | CONFIRMED, with three corrections of meaning | 8.27e3 and 1.656e4 reproduced; HB26 floor at their centre 3.05e4 | they are not all 99% limits and not the same criterion |
| 4a. the lump relaxes in 0.3-3 Myr / 2-5 Myr | CONFIRMED: ~0.3-1.5 Myr for 10-20 Msun; Gemini's value is 2-3 times too long for 10 Msun | see below | short in both |
| 4b. so it "cannot survive without a black hole" | UNDECIDED | alone it evaporates in 40-65 Myr; as the centre of a larger cusp it could be refilled | say "not expected", not "impossible" |
| 4c. the lump alone can bind the seven | REFUTED | adds 29 km/s: 64 -> 70 km/s; A and C move at 126 and 130 | 2.3-2.5e5 Msun of that shape needed |
| 5. curve | done | best 2.0-2.5e4; no compact mass worse by 24-65 | table below |
## 1. Stray rate
- [paper] 0.0026 +- 0.0003 per arcsec2 is counted at 20-90", quality cuts + colour-magnitude cut, uncorrected proper motions, and stars at least **3 sigma above** 62 km/s. That is their five-star sample, without B and G. Without the 3-sigma rule they give **0.0042**, which includes badly measured cluster stars. Auditor 08 missed this second number.
- [run] our catalogue, 10-30", main-sequence cut from my own running median (2 robust widths; **all seven pass**, worst is B at 1.5):

| selection | stars at 10-30" | rate | expected < 3" | P(>= 1) |
|---|---|---|---|---|
| repo (no colour cut, corrected motions, > 62) at 5.43 kpc | 47 | 0.0187 | 0.53 | 0.41 |
| + colour cut | 31 | 0.0123 | 0.35 | 0.29 |
| + colour cut, 3 sigma above 62 (**all seven pass this**) | 13 | **0.0052 +- 0.0014** | 0.15 | **0.14** |
| same, uncorrected motions (H24 selection) | 9 | 0.0036 +- 0.0012 | 0.10 | 0.10 |

- The last row agrees with H24. A cut 5 widths wide gives 0.0080, so the result is not driven by the width.
- 08's own colour cut wrongly rejects B and D. Its counts are therefore not those of the published sample; the direction of its finding stands. Seen star by star (field speeds spread evenly in log v from 62 to 400 km/s, field v_los from G26's 3% statement), the chance that any of the seven is a stray is 0.017 at 0.0042 and 0.085 at 0.0207. C: 0.011 and 0.056. [run]
## 2. Minimum masses with unknown depth
Total -2 sum ln P(bound) = 9 (joint probability 1.1%), seven stars, NIRSpec velocities, units 1e4 Msun, AvdM10 / HB26 / G26 centre.

| cluster potential | depth law | 9 | 4.6 (joint 10%) |
|---|---|---|---|
| 40" core (64 km/s) | all at z = 0 | 2.98 / 2.04 / 1.37 | 3.21 / 2.20 / 1.47 |
| 40" core | r^-1.75, z < 13" (or 50") | 3.29 / 2.32 / 1.63 (3.29 / 2.37 / 1.71) | 3.73 / 2.83 / 2.20 |
| 40" core | r^-1, z < 5" / < 13" | 3.37 / 2.43 / 1.80; 3.55 / 2.69 / 2.20 | 4.0-5.3 / 3.5-4.9 / 2.9-4.3 |
| flat 62 km/s | r^-1.75 | 3.29 / 2.37 / 1.71 | 3.82 / 2.90 / 2.32 |
| CMC null (70 km/s, with lump) | r^-1.75 | 2.98 / 2.15 / 1.47 | 3.46 / 2.63 / 1.99 |

- r^-1 out to 50" gives 3.9-4.7e4, but then most tracers are ordinary core stars; I do not count it as a fair prior.
- Without C (9, r^-1.75): 0.92 / 1.63 / 1.44. Without radial velocities: 1.44 / 1.47 / 1.27. The AvdM10 value rests on C's one spectrum; the other two do not rest on C.
- Centre free, Gaussian of 1" per axis around AvdM10 (H24 quote +-1"), 0.0042 strays: the rise reaches 9 at **1.97e4** (0.5": 1.91e4; flat +-3": 2.02e4; 0.0207 strays: 1.29e4). The centres of HB26 and G26 come from these same stars, so they must not be used as priors.
- Assumptions: all stars share one centre, no binaries, Gaussian errors. G26 say their velocity errors may be too small by up to 2.2 times; not tested.
## 3. Published limits [paper]
- **H24 > 8.2e3**: five stars, 2D speeds, cluster escape speed 62, z = 0, centre chosen to minimise the mass, nominal speeds. It has **no confidence level**. I get 8265.
- **H24 > 2.11e4 (99%)**: the same criterion plus accelerations, Gaussian depth prior of 0.022 pc (0.85"), centre prior set by the stars themselves, mass prior range 1-1e5. H24 say the *centre* is dominated by D's 2-sigma acceleration.
- **HB26 > 3.2e4 (99%), median 4.5 (+1.2 -0.7)e4**: five stars bound to **the black hole alone**, log-flat mass prior, no strays. The authors say H24's criterion is the more conservative one and that the choice changes the limit by 1.4-1.9. At their centre I get 3.05e4 (set by F) against 1.44e4 with H24's criterion and 2D speeds.
- **G26 >= 1.66 (+0.40 -0.16)e4**: ten stars (A-E, H-L; not F, G), 3D speeds, H24's criterion, mass-minimising centre. The errors are the 16-84% range of a **lower** limit; no 99% value is given. I get 16558; unchanged without C (K takes over), 8.1e3 without C and K.
## 4. The 0.13 pc lump (1.63e4 Msun, half-mass radius 0.204 pc) [run]
- Half-mass relaxation time as an isolated cluster: 0.47 / 0.34 / 0.27 Myr for 10 / 15 / 20 Msun, 2.8 Myr for 1.2 Msun. This reproduces 06.
- Local time at the half-mass radius with the full potential, the other remnants and the stars: 0.9-1.5 Myr (10 Msun), 0.5-0.8 (20), 5-9 (1.2). In the centre 0.6 / 0.35 Myr.
- Why the two auditors differ: different formulas (global against local), and Gemini shows no arithmetic. Its 2-5 Myr fits objects of about 1 Msun, not 10.
- Why this does not prove "cannot survive": outside 15" the remnants follow M(r) ~ r (slope 0.9-1.0 at 20-50"). The lump is the middle 5% of a 3.05e5 Msun cusp whose own relaxation time is 1.8-2.8 Gyr at its half-mass radius. A cusp of this kind is also what a collapsed black-hole subsystem can look like [argued]. Deciding it needs a Monte Carlo or N-body run without a central black hole.
- Binding: lump alone 29 km/s; everything else 64; together 70. It covers E, F and G, almost B, but not A, C, D.
## 5. -2 ln L of the fast stars, to add to D
Seven stars, r^-1.75 (z < 13"), centre free (1"), stray rate 0.0052; zero = lowest value in the 40" core at M <= 6e4. "Floor" = bound or not. "Full" = speeds given the 62 km/s cut (isotropic).

| M_BH (1e4) | 0 | 0.1 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| floor, 40" core | 46.6 | 41.1 | 23.2 | 14.8 | 11.4 | 8.5 | 6.0 | 4.3 | 2.2 | 0.9 | 0.0 |
| floor, CMC null | 23.6 | 21.7 | 16.5 | 12.3 | 10.0 | 7.3 | 5.1 | 3.6 | 1.7 | 0.5 | -0.3 |
| full, 40" core | 62.4 | 51.8 | 21.8 | 9.3 | 6.1 | 0.9 | 0.0 | 0.1 | 0.7 | 1.3 | 2.0 |
| full, CMC null | 38.2 | 29.0 | 13.4 | 9.2 | 5.2 | 1.5 | 0.8 | 0.9 | 1.4 | 2.0 | 2.6 |
| floor / full, 40", rate 0.0207 | 30 / 51 | 27 / 43 | 16 / 19 | 11 / 6.4 | 8.1 / 4.6 | 6.3 / 0.8 | 4.8 / 0.0 | 3.6 / 0.1 | 1.9 / 0.7 | 0.8 / 1.4 | 0 / 2.0 |

- Use "full"; keep "floor" as the cautious version. Never read an upper limit from "floor". A version that also uses the number and positions of the stars gives nearly the same (best 2.5e4, 5e4: +3.3).
- "Full", flat mass prior 0-1e5: 99% above 1.7e4, median 4.0e4, 68% range 2.5-6.7e4 (rate 0.0042; the long tail to high mass is weakly constrained). Without C the best is 1.5e4, without A 1.25e4, without radial velocities 2.5e4.
- Example with D of R2-9 (prior centre 0, first floor; best model per mass: CMC, CMC x 1.5, 40", 40"):

| | 0 | 1e4 | 2e4 | 3e4 |
|---|---|---|---|---|
| D, F814W < 18.5 / < 19.5 | 3.8 / 2.8 | 6.0 / 8.4 | 8.3 / 18.2 | 22.5 / 34.7 |
| + floor | 27 / 26 | 18 / 21 | 17 / 27 | 27 / 39 |
| + full | 42 / 41 | 15 / 18 | 9 / 19 | 23 / 35 |

- 1-2e4 is preferred in all four versions. No black hole is worse than the best by 6-33, 3e4 by 10-18. This is an illustration: D has no calibrated scale as a likelihood, and the 1e4 model borrows the fast-star curve of the CMC null.
## Smallest fixes
1. Doc 23 line 10: replace "~50%" by "about 15% for all seven together (0.0052 per arcsec2); 1% for C", and delete "without star C it is 5.5e3" as the alternative or give all three centres.
2. `chance_fast.py`: add the colour cut and the 3-sigma rule. Quote masses with depth, or say "all stars at z = 0".
3. Add the "full" row to D, and quote each published limit with its criterion.
## Not checked
Raw spectra, binaries, accelerations (HB26: < 1% on the limit), anisotropy, rates at 20-90" (the node sample stops at 30"), larger velocity errors, the "counts" version in a constant potential (it fails numerically at M = 0 and is not used).
