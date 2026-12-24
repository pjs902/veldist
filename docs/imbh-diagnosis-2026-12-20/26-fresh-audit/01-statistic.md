# 26-01. Audit of the central statistic D

Read-only audit, 2026-12-24, tip 955f8bd. Node copies have the same md5 as the repo for real_scan, eta_groups, density_read, mass_scan, mock_scan, equip_scan and resolve_linked (row_test and eta_prior not compared).
My scripts and outputs: `$N/tmp/audit26/01-statistic/` (a1-a4, t5-t7 .py, outputs .txt; one npz per start grid). "V" = verified by a run, "R" = reasoned only.
All D below: CMC shape without black hole at M/L 2.3 = 0, first start grid, flat floor 1e-4, prior centre 0 / -0.075.

## 1. Verdict

D is computed correctly and is a valid comparison of the likelihood of the core stars under *fixed, already fitted* models; it is not a profile likelihood, and the limits 5 and 16 are only calibrated for fixed weights.
A black hole of 3e4 or more is strongly disfavoured however I score the stars at F814W < 19.5, but "excluded, D >= 16 for every core shape" passes only narrowly in the brighter sample F814W < 18.5 (17.5), and fails there (8) once the missing fast tail is left out.
The softer statement "2e4 is close to excluded" is weaker than written: it needs the stars at 18.5-19.5 and disappears in the brighter sample.

## 2. Findings, worst first

### F1. 2e4 is not "close to excluded" in the F814W < 18.5 sample, and 3e4 only just passes
*Attacked:* doc 25, R2-9 table and (a) (F814W < 19.5 only); doc 23 "3e4 is excluded, 2e4 is close to excluded".
*Evidence (V):* I rebuilt D from the stars and models; it repeats `logs/r2_9_read1.log` to 0.1. The same log holds the brighter cut, but the R2-9 text does not quote it.

| model | < 19.5 | < 18.5 |
|---|---|---|
| CMC + 1e4 | 8.5 / 7.0 | 5.0 / 4.5 |
| CMC + 2e4 | 24.4 / 21.8 | 14.2 / 13.3 |
| 40" core + 2e4 | 15.4 / 13.5 | **4.5 / 3.6** |
| CMC + 3e4 | 38.0 / 35.0 | 21.5 / 20.3 |
| 40" core + 3e4 | 31.9 / 28.9 | 18.6 / 17.5 |

F814W < 18.5 is the approved Paper 1 baseline. There 2e4 in the 40" core is *allowed* by the project's own rule (D <= 5), and 3e4 passes 16 by 1.5 to 2.6, less than the quoted orbit noise of 3.5.
*Effect:* the upper limit rises from "about 2e4, nearly excluded" to "2e4 allowed, 3e4 disfavoured" for the baseline sample.
*Severity:* weakens a headline conclusion. *Confidence:* high.
*Fix:* always print both cuts. Name in advance the sample that decides.

### F2. The threshold of 16 is crossed or not depending on harmless-looking scoring choices
*Attacked:* `real_scan.py:24-55`, rule ">= 16 excluded".
*Evidence (V, t5.txt, t6.txt), F814W < 19.5 unless noted:*

| scorer | CMC+2e4 | 40"+2e4 | CMC+3e4 | 40"+3e4 |
|---|---|---|---|---|
| as used | 24.4 / 21.8 | 15.4 / 13.5 | 38.0 / 35.0 | 31.9 / 28.9 |
| models made 4-fold symmetric and averaged in 3 rings | 15.0 / 12.7 | 9.4 / 7.8 | 27.3 / 24.4 | 21.2 / 18.5 |
| only stars slower than 58 km/s, likelihood renormalised to that range | 16.0 / 13.8 | 11.5 / 9.6 | 23.6 / 20.7 | 22.6 / 19.7 |
| the same, F814W < 18.5 | 5.4 / 4.6 | -0.6 / -1.3 | **8.7 / 7.7** | **9.2 / 8.3** |

- A large part of D comes from the *absence* of fast stars. Beyond 58 km/s there are 15 stars; the null expects 20, CMC + 3e4 expects 34. This is real information if the tail of the orbit models is right, but it is the part of a model that depends most on the finite orbit set (32-40% of the model cells are empty).
- The dispersions alone (24 apertures, Gaussian likelihood, same eta treatment) give D = 12.2 for CMC + 3e4 and 5.6 for CMC + 2e4, against 38.0 and 24.4. So two thirds of D is the *shape* of the velocity distribution, not its width.
*Effect:* 3e4 stays disfavoured at F814W < 19.5 (18 to 38 in every variant). At F814W < 18.5 without the tail it is about 8, not an exclusion. For 2e4, D runs from -1 to 24.
*Severity:* weakens. *Confidence:* high for the numbers, medium for how far to trust the tails.
*Decisive test:* score mocks made from one start grid with models of another, with and without the tail (V < 58). Pass: mean D of the true mass changes by <= 3. Kill: >= 8; then use only the truncated score.

### F3. D is not a profile likelihood; the coverage numbers do not include the refit
*Attacked:* `mock_scan.py`, `eta_prior.py` (weights fixed at noise-free fits), rule "Delta < 5 = 2 sigma".
- (V by reading) The weights minimise a quadratic form of all data sets plus mass terms. D is then read from one part of the data only. For a fixed potential nothing guarantees that D is at its minimum, and D is not the rise of any function that was minimised. Example in the log: M/L 2.2 without black hole has a lower D than M/L 2.3 but is worse by 173 in all data.
- (V, `logs/b10.log`) Double use is real: refitting lowers -2 ln L of the core stars by 23-49 (F814W < 19.5). Most of it cancels between two models, but the difference moves by -7.1, -0.7, +10.8, +0.4: mean +0.9, **scatter 7.4 for one data set**. Doc 25 (A1) quotes only the mean, "+1 +- 4".
- (V, `logs/r1_8_eta.log`) "Delta < 5 covers >= 95.8%" with the new prior centre is confirmed, but only for fixed weights and one line of six masses, with no freedom in shape, M/L or refit.
*Effect:* a D of 5 to 16 has an error of about 7 (refit) and 2-3.5 (start grid) on top of the star noise. All "allowed / undecided" verdicts fall in this range. 3e4 at 30-38 is outside it.
*Severity:* weakens. *Confidence:* high; the 7.4 rests on four mocks.
*Decisive test:* 20 noisy mocks x (no black hole, 2e4, 3e4), each refitted: 60 fits of ~5 min. Pass: the true mass has D < 5 in >= 90%. Kill: <= 80%. Cheaper partial check: fit on a random half of the core stars, score the other half.

### F4. "It is the shape of the dark core" holds against star noise, but comes from two apertures
*Attacked:* R2-8 (c) and R2-9 (b): the 40" core without black hole is worse than the CMC shape by 9.7 / 11.3 and 7.2 / 8.4.
*Evidence (V, a4b.txt):* I expected this to be star noise. It is not: 60 star samples drawn from the fitted 40" model give D = -10.5 +- 5.4 for that model, so the observed +9.7 is 3.8 sigma away (2.8 at F814W < 18.5). Samples drawn from the CMC-shape model give +7.3 +- 6.2, as observed. Weights fixed; the refit scatter of 7.4 (F3) would reduce this to roughly 2 sigma (R).
*What remains (V, a3.txt, eta shift held at -0.10):* the apertures at 3.5" and 5.6" (514 of 5363 stars) give +14.9 of the total +11.8 (first grid) and +16.0 of +8.4 (second); the other 22 together prefer the 40" core. The second start grid uses the same stars, so it tests orbit noise only.
*Effect:* a preference inside ~6", for this one 40" core mass and M/L. "The centre wants 2.7e4 Msun inside 20 arcsec" is wider than the evidence.
*Severity:* cosmetic (wording). *Confidence:* high.
*Fix:* say where the signal sits; repeat with the two inner apertures left out.

### F5. Weights are fitted at one eta and scored at another
*Attacked:* `resolve_linked.py:343` (`solver_terms(0.0)`), `real_scan.py:84-89`.
*Evidence:* (V) every black hole model at F814W < 19.5 is scored at a shift of -0.05 to -0.15, but its weights were fitted at 0. The assumed eta in the core is 0.12-0.21 (median 0.13), the measured one 0.04-0.08. (R) The fit therefore expects faint stars about 1.0-1.3% too fast and pushes the core weights the wrong way. The size of the effect on D is unknown.
*Severity:* weakens until tested. *Confidence:* high that it is inconsistent, low on the size.
*Decisive test (4 refits, ~5 min each):* `solver_terms(-0.10)` for a5_lib35:1, 38:1, 38:2, 33:7. Pass: each D changes by <= 3. Kill: >= 8.

### F6. The prior centre -0.075 was measured partly with the same stars
*Attacked:* R1-8, use of centre -0.075. (R) Doc 20 measures the inner eta from HST stars that are also scored here, so the prior counts them twice.
*Evidence (V):* the effect is small. D(CMC + 3e4) is 38.0, 35.0, 33.0 and 38.3 for centre 0, centre -0.075, no prior, and shift fixed at -0.10; D(CMC + 2e4) is 24.4, 21.8, 20.0, 24.0.
*Severity:* cosmetic for the verdicts. *Fix:* use no prior, or one centre.

### F7. The switch between corrected and plain rows
*Attacked:* `real_scan.py:50`: a star gets the plain row in all models if the correction fails in any model of the list.
*Evidence (V):* reading models in pairs instead of all together moves D by <= 0.4 in this set. Deciding separately for each eta shift moves it by up to 1.8. A rule per star *and* model that limits the correction to a factor e^(+-0.5) needs no list and stays within 0.6 of the present D. With plain rows everywhere D shifts by up to 6 (CMC + 3e4: 44.0), so the correction itself is needed.
*Severity:* cosmetic. *Fix:* see section 4.

### F8. Small points
- "R < 30 arcsec" means aperture centres. 429 stars with R < 30" and F814W < 19.5 are not scored, and stars out to 35.8" are (V). The row test used the 5792 stars of the other definition. Cosmetic; say it in the paper.
- `eta_groups.factors` cuts eta at 0, so shifts below about -0.12 change little; heavy models sit there. (V: removing the prior changes D by <= 5, so harmless.)
- The printed eta is rounded to the grid step 0.05 (`real_scan.py:89`), as wide as its prior. Do not quote it as a measurement.

## 3. What I attacked and could not break

- **The numbers.** Independent assembly of the likelihood repeats the log to 0.1 (V).
- **3e4 in CMC-like remnants at F814W < 19.5.** 60 star samples drawn from the null model give D = 29.5 +- 8.6 for it; observed 38.0 (z = +1.0). 60 samples drawn from the 3e4 model give -22.9 +- 13.0; observed is 4.7 sigma away (V, a4.txt, weights fixed). Star bootstrap of the observed D: 21 to 55 (5-95%).
- **No single star or aperture drives it.** Without the 20 most influential stars D *rises* (30 to 45, before the prior term) (V).
- **eta cannot hide or create a 3e4 black hole.** See F6. It costs power, as the authors say (noise-free 36.8 to 25.4 in `b5exact.log`).
- **Flat floor.** 1e-4, 3e-3 and 1e-2 give 38.0, 38.8, 40.5 for CMC + 3e4 (V). The two floors never decide anything here.
- **Velocity range.** Grid half width 82.8 km/s, largest component 73.5, no scored star outside, border cells hold < 5e-5 of the model mass (V).
- **Membership cut.** Suspected of removing fast stars and so faking the missing tail. It does not: of the quality stars at R < 30", F814W < 19.5 with 50-64 km/s, 148 of 151 are members; the only ones removed above 61 km/s move at 163-345 km/s (V, t6.txt, t7.py). A speed bias of the *quality* cut itself is not checked.
- **Normalisation.** Model apertures sum to 0.995-1.004 before being normalised; none empty, no duplicate star, no missing magnitude (V).
- **Slope correction.** `r1_rows.log` confirmed: -1.9 without and +3.0 with the extra speed for a true Delta of 26. I read this log, I did not rerun it.

## 4. Simplifications

1. **Drop the second floor and one prior centre.** Four tables become one. Check: no verdict changes over all logged models (here: none changes from the floor; the centre moves D by <= 5).
2. **Replace the list rule by the limited correction per star and model:** `p = plain * exp(clip(corrected / plain - 1, -0.5, 0.5))`. Then D of two models never depends on a third, and the 1% assert goes. Check: |change of D| <= 1 for every pair (I find <= 0.6), and `row_test.py` stays within +-3.
3. **One scorer.** The loop "aperture, magnitude group, eta, widen, mix, log" exists in `real_scan.score`, `mock_scan.score`, `eta_groups.exact` and, as KL, `mass_scan.misfit`. Keep `real_scan.score` returning -2 ln L *per star*; bootstrap, tail cut and radial split then cost one line each. Check: the four `mock_scan.OLD` numbers.
4. **`real_scan.read` with LINES, CASES, chosen, verdicts** can go once B16 is archived; `density_read.py` does the job. Check: same D for the B16 models.
5. **Add, do not replace:** the 24-dispersion Gaussian D as a sanity line. It is not a substitute (it gives a third of D).

## 5. Not checked

- No refit was run, so F3 and F5 are bounded only by existing logs.
- The other models of R1 to R2-7 (old density) were not rescored; the tail and symmetry tests cover the new-density models on two start grids (symmetry: first grid only).
- Accuracy of the error covariances, PM zero points, the cluster centre, the quality cut against speed, and the fast stars (other auditors).
- Whether the +93 of CMC + 3e4 at 100-300" in the quadratic misfit (`fullreal_*.json`) is orbit noise or model freedom. It is most of its "all data" penalty, so I would not quote that penalty as evidence about the centre.
- The absolute quality of fit: my bootstrap uses plain rows, the real score corrected ones, so I do not interpret the absolute -2 ln L.
