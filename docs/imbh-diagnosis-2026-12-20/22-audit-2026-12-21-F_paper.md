# 22-F. Audit of the manuscript and the plan (2026-12-21)

Read: sample701.tex (0157582), tables, PDF, TASKS.md, doc 14; Grid v3 config, model table, posteriors and test JSONs on the node. ":n" is a tex line.

## Size now

24 pages, ~7,100 body words, 20 figures (16 marked STALE), 3 tables, 61 printed PS notes, 6 citations that print "?" (Noyola2010, Anderson2010b, Husser2013, EvansStrigariZivick2022, SmithXI, 2026ApJ..1006L...1W).

| section | words | figs/tables | PDF pages |
|---|---|---|---|
| Abstract, Intro | 860 | 0/0 | 1-2 |
| Data | 1,590 | 4/1 | 2-6 |
| Model | 670 | 1/1 | 6-8 |
| Fitting | 1,870 | 2/0 | 8-10 |
| Results | 760 | 12/1 | 10-20 |
| Discussion, Conclusions | 570 | 0/0 | 16-19, among floats |
| Appendices | 770 | 1/0 | 21-22 |

## Findings, most consequential first

1. **"We find M_IMBH = X +- Y" (abstract, :746, :933): unsupported.** Grid v3 posteriors (336 models, free rscale; median, 68%):

   | run | M_BH |
   |---|---|
   | kinematics only | 240 [160, 450], at the prior floor |
   | + fast stars, Goold offset | 11,900 [11,100, 12,800] |
   | + fast stars, Anderson centre | 29,100 [27,700, 30,600] |

   The assumed centre moves the mass 2.5x, far outside either error bar. *Test:* fast-star term with a free centre (doc 10 code, minutes).

2. **"Bulk kinematics measure the total central mass" (TASKS, doc 03): wrong inside ~20".** I integrated the MGEs of the two best cut18.5 models. M(<10") is 1.4e4 (027_009, no IMBH) and 3.6e4 (022_002, 2.5e4 IMBH); M(<100") is 2.32e5 in both. Four models agree to ~1% there; that is not an error bar. *Test:* M(<r) for all models near the minimum of the running 160-model re-solve; no new cost.

3. **"The cut removes the IMBH penalty": unsupported.** Reproduced: -31.6 with 022_002, +29.0 without; cut19.0 -37.6 / +31.7. An N-matched random subset also picks 022_002. The cut itself stands on data-level tests (doc 20 T2, T3b). *Test:* the same re-solve (15 models finished when read).

4. **Bulk chi2 differences below ~60 are not evidence.** In both IMBH-injection mocks the true model loses to a no-IMBH model, by 44 and 63 (14 and 31 counting only the mocked datasets). Best-against-best, null mocks give +76/+82 and IMBH mocks +21: informative, but offset against the IMBH.

5. **The Methods describe a different grid.** Wrong against Grid v3:

   | item | paper | Grid v3 |
   |---|---|---|
   | models | 184 | 372 |
   | LVM | fitted | absent |
   | f_M prior | 0.5-2 | 0.5-10; **best fit 6.5, outside the paper's prior** |
   | M_BH lower edge | 10^3.5 | 10^2 |
   | M/L lower edge | 2.4 | 2.1 |
   | regulariser | ridge 0.03 | Pearson-KL 0.5 |
   | solver, integrator | ADMM, DOP853 | mf_wseqp, dprkn8 |
   | likelihood scale | T = 2000 | kappa = 0.69 |

   HST is still the all-magnitude pack (610,822 stars; baseline is 102,465).

6. **chi2/N and sqrt(2N) mean nothing here.** Best kinchi2 is 10,830 for ~798,000 rows (0.014 per row). Delete that column and :602-615.

7. **Total mass is unexplained.** Best models have 3.2e6 in stars plus 2-3e5 in remnants; the Intro quotes 2.5e6.

8. **"The next grid frees p" (both CLAUDE.md files): stale.** Grid v3 already frees p (0.90-0.999). Its best models sit at u - p ~ 1e-5, on the allowed edge.

9. Bins ">~100 stars" (:205): minima are 83 (MUSE), 18 (RVS). Outer sigma_T/sigma_R has several conflicting values (:928).

**Exact-likelihood leftovers:** the text is clean apart from repeated Paper II pointers. Figures r10 (anisotropy) and r12 (hold-out) still show per-star fits. TASKS.md's queue header still points to "Grid v4 Exact-LL".

## Ingredients

| ingredient | verdict | evidence |
|---|---|---|
| veldist histograms | KEEP | the method |
| F814W < 18.5 | KEEP, one paragraph | T2, T3b |
| MUSE, HST, Gaia PM; RVS in one line | KEEP | RVS contrast +0.7 |
| LVM | CUT | not in the grid |
| outer HST/JWST fields, relative HST treatment | CUT | not fitted / not adopted |
| triaxiality | KEEP for now | axisymmetric version of one model is 272 worse, not re-optimised; test: 96 models, 630 core-h |
| free u | ONE-LINE CHECK (set u = p) | finding 8 |
| CMC and Plummer dark families | KEEP both | they bracket the limit |
| family C, tail pack, per-shell tempering | CUT | no result needs them |
| fast stars | REPLACE by the doc 10 closed-form term | |
| core star-by-star "flagship" | CUT from Paper 1 | not run, adds an outlier model; **user agreed to it 12-20, so user decides** |
| hold-out, core counter-rotation (p ~ 0.05-0.07) | CUT | nothing shows they change M_BH |

## Proposed paper (~13 pages)

**Message:** Orbit models of omega Cen fix the mass inside ~100" but not how much of it is a black hole; the fast stars require at least ~1e4 Msun, and the upper end depends on assumptions.

**Results:** (1) DR4 anisotropy and rotation profiles; (2) M/L, shape and M(<r); (3) bulk data alone do not determine M_BH; (4) fast-star 99% lower limit, now 1.2e4 (cored) and 0.85e4 (compact), for a 1/M prior and Grid v4 backgrounds; redo on the final grid.

**Outline (pages):** Abstract and Intro 1.5; Data and cut 2.5; Model and fitting 3; Results 4; Discussion and conclusions 1; Appendix 1.

**Figures (7):** 1 coverage; 2 dispersion, rotation and anisotropy profiles with the model; 3 veldist demo; 4 magnitude-cut test; 5 residual maps; 6 M(<r) for both families; 7 M_BH: bulk profile, mocks, fast-star limits.

**Tables (2):** data; parameters with results.

**Delete:** d4, m4, m5, r4, r7, r9, r10, r12, the four r11 maps, r_fits, r2; sections 5.3, 5.4, 6.2, 6.3; the Euclid/Roman paragraph.

**Keep in the appendix:** veldist calibration; one paragraph on integrator, solver and seed noise.

**Plan (doc 14):** families A and B only (~3,800 core-h), once the tracer MGE is settled (doc 21).

## Holds

Row counts, distance rescaling and tidal-radius arithmetic; the four veldist numbers I traced to docs/validation.md; point against extended is +70.9 triaxial and -3.1 axisymmetric at 1.5e4.

## Not checked

Goold+26 numbers; data-section kinematics against catalogues; posteriors on 372 models; wording of cited claims.
