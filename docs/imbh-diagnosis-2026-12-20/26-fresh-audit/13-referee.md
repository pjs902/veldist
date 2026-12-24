# 13. Referee report and the simplest route (fresh audit, 2026-12-24)

Scripts and star cache: node, \`$N/tmp/audit26/13-referee/\` (\`jeans.py\`, \`run2.py\`, \`run3.py\`, \`run4.py\`, \`rescore.py\`, \`held2.py\`).
[ran] = I ran it. [read] = taken from code, logs or docs. [reasoned] = argument only. dark20 = dark mass inside 20", black hole included.

## 1. Verdict

1. "No black hole is needed, and 3e4 fits worse" survives my attacks, but only at one constant M/L of ~2.3-2.4 and for the few remnant shapes tried; it is a conditional limit, not a measurement.
2. A spherical Jeans model with a Gaussian star likelihood gives the same answer in seconds (+12 for 3e4 at M/L 2.4) and shows the weak point: at M/L 2.7 the penalty is gone (+0.6), and with M/L free the same stars prefer 3-4e4.
3. The paper can defend a dark mass inside 20" and a conditional black hole limit. It cannot defend a black hole against remnant verdict, or a preferred core shape.

## 2. Findings, worst first

### F1. The black hole limit is a limit on M/L. Breaks "3e4 excluded" as an unconditional statement
- *Attacked:* doc 23, answer; doc 25, R2-9 (a). Models: \`a5_library.py:86-94\`. The CMC line holds the mass inside 100" at 1.239e5 and runs at M/L 2.2 and 2.3; the 40" line at 2.3 and 2.4. One M/L at all radii.
- *Evidence [ran],* \`run3.py\`, \`run4.py\`: spherical Jeans, 26,061 HST stars at R < 100", F814W < 18.5, black hole + free remnant mass (CMC shape), anisotropy <= 0 at the centre and free outside. -2 ln L + priors, minus the lowest of each row:

| M/L inside 100" | none | 1.5e4 | 3e4 | dark20 of the three (1e4) |
|---|---|---|---|---|
| 2.2 +- 0.02 | 0 | 8.6 | 22.4 | 3.1, 4.3, 5.5 |
| 2.3 +- 0.05 (ends at 2.38-2.43) | 0 | 3.7 | 12.4 | 2.6, 3.7, 4.8 |
| 2.5 +- 0.02 | 0 | 0.1 | 6.2 | 2.2, 3.4, 4.6 |
| 2.6 +- 0.02 | 2.9 | 0 | 3.4 | 1.9, 3.1, 4.3 |
| 2.7 +- 0.02 | 6.0 | 0 | 0.6 | 1.6, 2.8, 3.9 |

  With M/L free it goes to 2.6-2.9, and none / 1e4 / 2e4 / 3e4 / 4e4 read 10.4 / 6.0 / 2.8 / 0.7 / 0. The 40" and 60" shapes behave the same (none: +17 to +22).
- *Why it matters:* the limit comes from the M/L that the data at larger radii impose. The data sets disagree on it (HST 2.37, Gaia 2.19, MUSE 2.09 [read]), and an inward rise (white dwarfs, neutron stars) is open problem C3, untested. All-data chi2 rejects a *constant* M/L of 2.6+; it says nothing about a gradient.
- *Caveat:* my model is spherical; its M/L scale can be off by a few %. For one potential its dispersion is 0.5-1% below the orbit model at R < 50", 1-2% below at 50-150". The direction of the effect is safe, the exact M/L where the sign turns is not.
- *Severity:* breaks the unconditional form. Confidence: high on the dependence, medium on the numbers.
- *Decisive test:* orbit models with M/L 10% and 20% higher inside 100" than outside, for none / 2e4 / 3e4, remnant mass re-tuned (3 values): 18 models, two start grids. *Pass:* lowest D(3e4) - lowest D(0) >= 16 at both gradients. *Kill:* <= 9 at 10%.

### F2. The headline depends on faint stars and their assumed speed law. Weakens the 2e4 limit
- *Found in the raw log before I saw the correction (audit 03, commit 4e9b748):* at F814W < 18.5, the Paper 1 baseline, best-shape 2e4 is +4.8 / +3.9 (allowed) and 3e4 +19.1 / +17.9.
- *New [ran],* \`rescore.py\`: the preferred extra-speed exponent of the 2e4 and 3e4 CMC models sits at the end of the shift grid (-0.30) with a flat prior. \`eta_groups.py:47\` cuts the exponent at zero, so "no extra speed at all" is their best fit. A flat prior lowers D(3e4) only from 38.1 to 32.9, so the prior is not the main driver.
- *Also [read]:* the refit fixes the shift at 0 (\`resolve_linked.py:343\`), the score then frees it. Models scored at -0.15 were never refitted there. Size unknown.
- *Fix:* one baseline (< 18.5), the other cut in an appendix. *Test:* refit CMC + 3e4 and none at shift -0.15; kill the concern if D changes by <= 3.

### F3. D has a star-noise error of 5-10 that is never quoted. Weakens the core-shape result
- *Evidence [ran],* \`held2.py\`: error of D from the star-to-star scatter; stars at F814W 19.5-21.5, R < 30" (4,014 stars) were NOT used in the refits, so they are an independent check. Expected values: 16 star samples drawn from the models, weights fixed. Prior centre -0.075, reference = CMC shape, no black hole:

| | fitted stars (< 19.5) | held-out stars | held-out, expected if none / if 3e4 is true |
|---|---|---|---|
| CMC + 2e4 | +21.6 +- 7.2 | +1.0 +- 6.1 | +6.8 +- 4.1 / -8.8 +- 8.6 |
| CMC + 3e4 | +34.9 +- 9.6 | +9.4 +- 7.1 | +12.6 +- 4.0 / -10.5 +- 11.1 |
| 40" core, none | +11.6 +- 6.8 | +1.6 +- 5.4 | +4.6 +- 4.1 / +9.5 +- 4.7 |
| 40" core + 3e4 | +28.4 +- 8.5 | +2.0 +- 6.2 | +9.0 +- 4.3 / -8.2 +- 9.3 |

- *Reading:* held-out stars agree with "no black hole" and lean against 3e4 by ~1 sigma in the CMC shape, not at all in the 40" core. They exclude nothing on their own, and give no support to the CMC shape over the 40" core. "The centre wants 2.7e4, spread out" (R2-8) is a 1.7 sigma preference, picked after trying several shapes; the second start grid uses the same stars and does not test this.
- *Overfitting hint [ran],* \`held.py\`: the orbit models beat a two-parameter Gaussian by 132 and 114 on the two fitted groups (2,536 and 2,827 stars) but by 77 on 2,675 held-out stars. So most of the gain is real (shape of the distribution, rotation) and perhaps ~40 is fitted noise. Magnitude also differs, so this is only suggestive.
- *Decisive test:* two-fold cross-validation at R < 30": refit on half the stars, score the other half, swap. None and 3e4, CMC shape and 40" core: 8 refits (9-14 min each by R1-4). *Pass:* summed held-out D(3e4) >= 16. *Kill:* <= 9.

### F4. "veldist-based" is not what the code does. Breaks the methods text, not a number
- *Evidence [read]:* \`eta_groups.build\` takes the matrix F and the slope g from the star rows; the veldist histogram only sets the expansion point h0. \`full_terms.py\` does the same for Gaia, MUSE and RVS, with a Grid v3 model as expansion point. The refit is thus a second-order form of the star likelihood, not a fit to veldist histograms.
- The draft (\`sample701.tex:124-125, 502-506\`) says histograms are fitted, the covariance is ignored, and a per-star likelihood is deferred to Paper II. All three are now wrong for the central test.
- *Is fitting with one statistic and judging with another defensible?* Yes, if stated as it is: one likelihood of the stars given the model histogram of their aperture, expanded for the solver, evaluated exactly for the comparison. No, if sold as "chi2 of veldist histograms, then an exact likelihood".
- *Fix:* rewrite those lines. If the user wants a truly veldist-based paper, quote the refit Q as the result and the exact value as a check.

### F5. Pass and kill limits are not error bars. Weakens every "allowed / excluded"
- The limit 5 comes from fixed-weight mocks of one model pair (B8b), with the right family, M/L and shape; 16 was set by hand. Verdicts then take the best of many models, the worst of two floors and two prior centres. No false-exclusion rate exists for that procedure.
- *Test:* the final recipe on 10 noisy mocks each of none and 2e4, with refits, starting from a core family that is NOT among the fits. *Pass:* the 95% dark20 range covers the truth in >= 17 of 20. *Kill:* <= 14.

## 3. The referee's five objections, and the test that answers each

1. *"You assume one M/L."* -> gradient test of F1.
2. *"You tested a handful of dark profiles, one of them grown around a 5e4 black hole."* -> replace families by a free dark profile: black hole + three Gaussians (5", 20", 60"), masses >= 0. Quote enclosed mass from all models within the limit.
3. *"Your likelihood differences come from the stars you fitted."* -> cross-validation of F3.
4. *"One cluster shape, halo and rotation, from a model at the sampling edge (u = p)."* -> repeat none / 3e4 for three other shapes that fit all data. Pass: D(3e4) - D(0) moves by <= 5.
5. *"The bound fast stars need 1.2e4 to 2.8e4, your limit is ~2e4. Which is it?"* -> one joint likelihood with a background term (0.65 chance stars expected), marginalised over the centre. Pass: the allowed ranges overlap for >= 2 of 3 centres; otherwise report a tension.

## 4. What I attacked and could not break

- *Sign of the result (3e4 worse than none), CMC shape:* the same in the orbit models, in spherical Jeans at M/L <= 2.5 and, weakly, in the held-out stars [ran].
- *Centre of the binned stars:* moving it by 2" in three directions changes the 3e4 penalty from 12.4 to 10.8-13.3 [ran].
- *Proper motion errors:* x0.8 and x1.2 give 12.6 and 12.0 [ran]. Median error 1.6 km/s against 20 km/s.
- *Table of R2-9:* the values at F814W < 19.5 repeat the raw logs; my re-score repeats D to ~1 [ran].
- *My Jeans code:* Plummer sphere to 0.3% in sigma^2 [ran].

## 5. The simplest defensible analysis

**Statement:** dark20, and the black hole mass allowed as a function of the dark mass around it, at R < 30-100".
1. HST stars, F814W < 18.5, R < 100"; Gaussian star likelihood; Jeans with black hole + free dark Gaussians + M/L with one gradient parameter + anisotropy. Runs in minutes. Use an axisymmetric Jeans code before publishing: the cluster is flat.
2. The same parameters on ~30 orbit models near the Jeans solution, as the check that a positive distribution function exists. This replaces the hunt over families.
3. Fast stars as a separate lower limit, then the joint statement of objection 5.

**Error budget for dark20** (centre ~2.5e4):

| source | size | basis |
|---|---|---|
| dark profile family and black hole share | 1.9-4.3e4 (all entries of the F1 table with penalty <= 5) | [ran] |
| M/L 2.3 -> 2.7 | -1.0e4 at fixed black hole mass | [ran] |
| star noise | 2 sigma -60 / +40% with free profile | [read] B15 |
| wrong star density | <= 0.4e4 if M/L is free | [read] R1-9 |
| centre 2", errors 20% | < 0.1e4 | [ran] |
| distance 1% | 3% (mass goes as distance cubed for proper motions) | [reasoned] |

**Which present steps are needed**

| step | effect on D | keep? |
|---|---|---|
| exact star likelihood | the statistic itself | yes, the only one quoted |
| HST full covariance / star terms in the refit | independent cells were biased by ~55 in mocks [read] | yes |
| average over start grids | 2-3.5 | yes, two grids per quoted model |
| full covariance of Gaia, MUSE, RVS | <= 1.1 (R2-5) | user rule: keep, do not test again |
| pooled expansion points | none on the exact score at given weights | one fixed fitted model for all sets |
| two stray-star floors | <= 1.3 in every row of the R2-9 logs | one floor (1e-3), one line in the text |
| two prior centres | 0-6 (< 19.5), ~0-3 (< 18.5) | one measured centre, or a flat prior |
| two magnitude cuts | up to ~17 (11 for 2e4 in the 40" core) | baseline < 18.5; the other in an appendix |
| core families | up to ~10 | replace by the free profile |
| veldist histograms | expansion point and figures only | keep for maps and display |

## 6. Methods section a reader would accept (~200 words)

> We model omega Cen with triaxial Schwarzschild orbit models. The potential consists of the stars, with a mass-to-light ratio that may change inside 100", an extended dark component described by three Gaussians with free masses, and a black hole. For each potential the model predicts the velocity distribution in every aperture. The likelihood of the data is the product over stars of this distribution convolved with the measurement error of the star, plus a small constant fraction of outliers. To solve for the orbit weights we expand this likelihood to second order around a fitted model, which retains the covariance between velocity cells. Models are then compared with the exact likelihood. We deconvolve the velocity distributions with veldist for display and to define the expansion point. The central mass is judged on HST stars with F814W < 18.5 inside 30", where the dependence of velocity dispersion on stellar mass is negligible. Each quoted value is the mean over two orbit libraries. Confidence limits are calibrated on mock data that are fitted in the same way, and we verify them on stars withheld from the fit. We report the enclosed dark mass, and the black hole mass allowed for each amount of extended dark mass. Fast stars give an independent lower limit.

"Negligible" and the mock and withheld-star sentences are true only after the tests in F3 and F5.

## 7. Simplifications without loss

- *Score once:* drop the second floor and the second prior centre from \`density_read.py\`. Check: the R2-9 verdicts at the kept setting do not change.
- *One expansion point:* the null model for HST as in \`full_terms.py\`. Check: exact D of three refits (none, 2e4, 3e4) changes by <= 1.
- *Jeans first:* \`jeans.py\` + \`run3.py\` (~200 lines) shows in a minute which corner of M/L, dark mass and black hole deserves orbit models. Check: same ordering as the orbit models at the same M/L (true for the CMC shape above).
- *Stop the pass / kill tables per round;* replace them with one profile likelihood over (black hole, dark20, M/L).

## 8. Not checked

Solver certificates, fast-star membership and accelerations, the isochrone behind the speed law, Gaia and MUSE frames, the CMC profile source, any literature value (none is cited as verified here). No refits were run. The Jeans anisotropy sits at its bound (0 at the centre); no flattening or rotation term; its limits are not calibrated on mocks.
