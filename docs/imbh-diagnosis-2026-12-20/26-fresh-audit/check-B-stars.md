# 26, check B: star data and selection behind D (second check, 2026-12-24)

Claims 1 to 4 on reports 07, 10 and 01. Own scripts and outputs: `$N/tmp/audit26/check-B-stars/` (b1 to b10; node 13 and 12). No refits: all orbit weights fixed.
D counts from the CMC shape without a black hole at M/L 2.3, first start grid, floor 3e-3; "a / b" = prior centre 0 / -0.075. "Best shape" = lowest D of the available shapes (1e4: CMC, 1.5 x wider; 2e4: CMC, wider, 40" core; 3e4: CMC, 40" core).
The project scorer (`real_scan.score`), run by me, repeats the log to 0.2.

**My scorer.** Star by star (own error, own speed factor). The model density is smooth inside the 7.2 km/s cells and keeps each cell mass. Two rules: a spline, and an exponential slope inside each cell. On the corrected motions they agree with the project scorer to 3 to 4.

## Rulings

| claim | ruling | my number |
|---|---|---|
| 1a. the local correction adds ~2 km/s of shared noise | CONFIRMED | 2.3 / 2.2 km/s per axis, listed 1.64 / 1.60 |
| 1b. raw motions lower D by 6 | REFUTED as physics: mostly the scorer | project scorer -8, smooth scorers -1 to -3 |
| 2a. few stars above 60 km/s are kept | CONFIRMED | 2 of 27 at 60-80 km/s |
| 2b. so real fast stars are lost and D is too high | REFUTED as main effect | real fast stars pass like slow ones |
| 3a. the limit comes from R = 10-30" | CONFIRMED | 72 to 98% of D(3e4) |
| 3b. it comes from stars at 40-60 km/s | REFUTED | 19 to 29%; the lack of stars above 60 gives 28 to 48% |
| 4. both corrections together | see table | 3e4: 15-17 (< 18.5), 28-34 (< 19.5) |

## Claim 1: the local correction

- **Shared noise.** Covariance of the correction between two stars (km/s)^2, by separation: 2.1 (< 1"), 1.7 (2-4"), 1.35 (4-7"), 0.5 (10-12"), 0.1 (15-20"), 0 beyond.
- **The listed error is too small by a factor of about 1.4.** The catalogue paper (oMEGACat II, Sect. 5.3) uses a clipped *median* of 150 neighbours within 0.5 mag, but quotes sigma/sqrt(150), the error of a mean. A median has 1.25 times that. My rebuild from the neighbours correlates 0.70 with the catalogue's correction.
- **The scored velocities do not show a positive covariance** (-1.1 +- 0.5 below 4"). The neighbours' own motions are in the correction with a minus sign. A positive shared-noise covariance alone would therefore be wrong; the full one is equivalent to going back to the raw motions (reasoned, not run).
- **Which version is right?** The paper recommends the correction for faint stars in the outer fields and calls the centre a trade-off between larger statistical errors and residual trends (Sect. 9.1.2). oMEGACat VI uses the corrected motions everywhere.
  - At R < 30", F814W < 19.5 the raw aperture means scatter as star noise predicts: chi2 40.4 for 46. I see no trend to correct there, so raw is the better choice.
  - At 30-60" (F814W < 21) raw means have an excess of ~1.7 km/s. Keep the corrected motions outside 30".
- **Cell handling.** With raw errors of 0.2 km/s the project rows see only the cell, not where the star sits inside it.
  - Observed stars, 3e4 best shape, < 18.5: project scorer 19.1 to 10.8; spline 18.1 to 16.7; slope 16.4 to 15.5.
  - 2e4 best shape, < 19.5: project 15.9 to 7.9; spline 15.9 to 15.2; slope 15.0 to 12.3.
  - Mock stars (12 draws, smooth null model), D(3e4, CMC), < 19.5: project rows 22.5 raw, 29.8 with noise; spline 32.5 / 31.3; slope 31.7 / 30.5 (+-2). The project rows lose 7 to 10 when errors are small, the smooth rules nothing. The mocks are smooth by construction, which favours the smooth rules.
- One fresh draw of independent noise of the listed size moves D by 2 to 4.

## Claim 2: selection against speed

- **Kept by the quality cut** (R < 30", raw speed): bright stars 0.83 below 50 km/s, 50 of 62 at 50-55, 11 of 15 at 55-60, 0 of 3 at 60-80. For 18.5-19.5: 0.75, 45/67, 26/38, 2/24.
- **The rejected fast ones are nearly all bad measurements.** Of the 37 rejected stars at 60-122 km/s only 3 have chi2 < 5 (61.7, 62.5, 116.5 km/s); fast star E (chi2 5.7) is a fourth that is probably real. The rest have chi2 7 to 49. No well-measured bright star above 60 is missing.
- **Independent test with truly fast stars.** Field stars move at 176 km/s against the cluster. Pass fraction, background subtracted, against cluster stars of the same place and magnitude:
  - bright: 0.80 +- 0.08 against 0.78 (100-200"), 0.85 +- 0.05 against 0.85 (200-400");
  - 18.5-19.5: 0.69 +- 0.09 against 0.76, 0.85 +- 0.06 against 0.84.
  - R < 100": 8 of 12 and 11 of 15 kept before background subtraction, about 0.9 after it. At R < 30" there are only 2 such stars, both kept.
  - So speed itself does not remove a star, to about 10%. The correct selection term is close to flat and changes D by about 0.
- **If the loss were real** (term normalised per aperture and model, corrected motions, spline, 3e4 best shape): < 19.5 32.4 / 29.2 becomes 18.6 / 15.3 with the measured fractions, 24.6 / 21.7 with a cut at 60. < 18.5: 18.1 / 17.3 becomes 10.7 / 10.0 and 11.6 / 10.9. Report 10's arithmetic is right; its premise is not.
- **Why 07 and 10 disagree on the tail.** 10 expects 17.5 stars above 60 km/s without a black hole, 07 expects 5.9. Report 10 adds a flat share of 1e-3 (3 stars) and blurs flat cells (8.4 grows to 16 in my copy). With smooth cells I expect 3.7; seen: 2 (raw), 5 (corrected). The model without a black hole has no tail problem. With 3e4 (CMC) 12.9 are expected.

## Claim 3: where D comes from

D(3e4, CMC), eta shift fixed at -0.10, slope rule. By speed I add the change in expected counts, so the parts sum to D.

| sample | total | 0-30 km/s | 30-40 | 40-60 | > 60 | R < 10" | R 10-30" |
|---|---|---|---|---|---|---|---|
| corrected, < 18.5 | 17.5 | 5.6 | -1.3 | 5.0 | 8.4 | 1.4 +- 4.4 | 15.7 |
| corrected, < 19.5 | 33.0 | 13.3 | -1.1 | 8.4 | 12.4 | 5.7 +- 6.7 | 28.2 |
| raw, < 19.5 | 39.7 | 13.7 | 2.7 | 8.0 | 15.2 | 10.8 +- 6.5 | 28.7 |

- If the model without a black hole were true, R < 10" should give about half of D (8 of 17, bright stars). It gives 1.4 +- 4.4. The innermost stars do not exclude a black hole; the limit is "too much mass at 10-30 arcsec".

## Claim 4: raw motions and selection together (best shape for each mass; range = the two smooth rules)

| selection term | 1e4 < 18.5 | 2e4 < 18.5 | 3e4 < 18.5 | 1e4 < 19.5 | 2e4 < 19.5 | 3e4 < 19.5 |
|---|---|---|---|---|---|---|
| flat (field stars; my best value) | 0 to 2 | 2 to 3 | **15 to 17** | 3 to 7 | 11 to 15 | **28 to 34** |
| 40% of real stars above 60 lost | -2 to 0 | 0 to 1 | 11 to 13 | 0 to 4 | 6 to 11 | 19 to 26 |
| all rejected stars real (extreme) | -3 to -1 | -2 to 0 | 8 to 10 | -2 to 2 | 4 to 9 | 14 to 21 |

- Star noise (bootstrap) on D: 3e4 +-6.4 (< 18.5), +-8.9 (< 19.5); 2e4 +-4.8 and +-6.9. Floor 1e-4 instead of 3e-3 changes D by <= 2.
- **Verdict:** < 19.5: 3e4 excluded, 2e4 and 1e4 undecided. < 18.5: 1e4 and 2e4 allowed, 3e4 sits on the limit of 16 and is not safely excluded.

## Smallest fix

1. Score raw motions at R < 30" with a density that is smooth inside the cells. Never use the present rows with errors far below 7 km/s.
2. If corrected motions stay, multiply the correction part of their errors by 1.4.
3. No selection term in the main number. Quote D with a cut at 60 km/s beside it as a robustness line, and the star noise with every D.

## Not checked

Refits with raw motions; a full covariance for the corrected motions; selection at R < 10" from injected stars; the field-star test has only 2 stars at R < 30".
