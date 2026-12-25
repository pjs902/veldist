# 22-A: audit of the central likelihood and the fast stars (2026-12-21)

Recomputed from code, node outputs and packs. No node jobs. fin0/0.5/1/2 = inner dark mass (scaled sigma < 15") x 0/0.5/1/2.
S = bulk chi2 + central -2 ln L.

**Bottom line.** M_BH = 100 fails because stars A and C exceed the escape speed: physics, not an orbit-library artefact. That is a lower limit of
roughly (0.5-0.8)e4 with a free centre. It is not evidence for 1.5e4. The hybrid likelihood adds almost nothing to plain chi2: cut it.

## Findings, most consequential first

1. **"fin0/15k is best": unsupported as a mass measurement.**
   - Before the member rule, the best model is fin1/M_BH=100 (S = 66777.0), ahead of fin0/15k (66847.2) by 70. fin0/15k wins only once every M_BH=100 model is struck out.
   - Only 100, 1.5e4, 3e4 and 4.5e4 were run. Nothing tests 0.5-1.2e4.
   - All 16 models keep q, p, u, viewing angle, M/L and the outer dark mass of Grid v3 row 318, optimised at **M_BH = 165** (`base_and_masses.json`). This favours low M_BH.
   - Effect: do not quote 1.5e4. Test: profile M_BH with the other parameters free in the next grid, with nodes at 0.5e4 and 1e4.

2. **The hybrid term does not change the answer.** Delta from M_BH=100 to 1.5e4:

   | | plain chi2 | S | bulk part | central part | of which 7 fast stars |
   |---|---|---|---|---|---|
   | fin0 | -152.9 | -199.4 | -124.5 | -74.9 | -13.6 |
   | fin1 | +193.3 | +220.6 | +188.8 | +31.8 | -14.5 |

   The 16-model order is the same, except that places 2 and 3 swap. The bulk decides; the fast stars pull towards larger M_BH but are outvoted.

3. **"No orbit reaches A or C": holds, with one grid artefact.**
   - Escape speed to infinity at R = 0.27-0.9", M_BH=100: 69-70, 72-73, 75-76 and 81 km/s (fin0 to fin2). A moves at 114.8 +- 2, C at 98.0 +- 2. A denser library cannot help.
   - Edge: C falls in the open border cell, which starts at 75.6 km/s. fin2 (81 km/s) therefore "hosts" C although C is unbound there. A needs > 91.8 km/s, so its exclusion is safe.

4. **Member rule (C_s = 0): a selection on the outcome.** `build_central` removes field and bad-measurement terms only for seven stars chosen for being fast. For M_BH >= 1.5e4 it shifts S by only 2-9. Its real effect is to exclude M_BH=100.
   - Three other stars move at 113-218 km/s at R = 4.7, 9.8 and 15.3", above v_esc even at 4.5e4, so interlopers exist.
   - Simple justification: that density (3 in 775 arcsec^2) predicts 0.010 stars within 0.9"; two are seen (P ~ 5e-5, radius chosen after the fact).

5. **Field density for fast stars: too high.** The pack expects 7.3 field + 1.6 bad stars above 80 km/s. It has 5, or 3 without A and C (P = 0.02). `calibrate_fbad.py` also divides full-sample field counts by a 40,000-star subsample (about 1.45x too high). A factor 3 changes a field-dominated star by 2.2 in -2 ln L: no effect on the ranking.

6. **Doc 15 mass (3.35e4 cored, 2.77e4 compact): reproduces, but the limits are too tight.** My coarser scan, in 1e4 Msun:

   | change | cored median, 99% limit | compact median, 99% limit |
   |---|---|---|
   | as doc 15 | 3.40, 2.06 | 2.77, 1.60 |
   | true cut (3 sigma above 62) | 3.23, 2.00 | 2.57, 1.56 |
   | NIRSpec v_LOS for A-E | 3.80, 2.68 | 3.49, 2.12 |
   | centre free (0.5" about AvdM10) | 4.00, 1.85 | 3.27, 1.34 |

   - Doc 15 tested NIRSpec for E only.
   - Backgrounds are fixed no-IMBH rows from Grid v4 (not Paper 1), with only M_BH varied. The assumed star cusp sets the upper end.
   - Search volume: not needed, because each star is conditioned on its R.
   - Effect: quote a lower limit, not a median.

7. **S omits the mass chi2** (302-566 across models). Adding it cuts fin0's gain from -199 to -140 and drops fin0/15k from 2nd to 3rd.

## Simplification verdicts

| Ingredient | Verdict | Evidence |
|---|---|---|
| Hybrid per-star likelihood and solver | **CUT** | same ranking as plain chi2 (2) |
| Bad-measurement calibration, f_bad scans | **CUT** | Delta S (fin1, 1.5e4) stays 218-253 for every choice |
| Member runs | **CUT** | equivalent to a v_esc check (3, 4) |
| Fast stars | **REPLACE BY SIMPLER** | one table: minimum M_BH that binds A and C in each potential |
| Eddington DF, selection term, cusp variants | **MOVE TO ONE-LINE CHECK** | 99% limit moves 1.3-2.7e4 with the assumptions (6) |
| Accelerations | **CUT** | change -2 ln L by <= 1 (doc 10, not rerun) |
| HB26 re-estimate | **MOVE TO ONE-LINE CHECK** | "including the cluster potential lowers their floor" |

**Replacement for the paper:** M_min = (v^2 - v_esc,cl^2) R / 2G (sky speed and distance only). Largest value over the five robust stars:

| background | AvdM10 centre | HB26 centre | lowest over any centre | same, speeds - 3 sigma |
|---|---|---|---|---|
| cored | 1.42e4 | 1.64e4 | 0.85e4 | 0.72e4 |
| compact | 0.95e4 | 1.32e4 | 0.60e4 | 0.46e4 |

**Cheapest decisive test:** evaluate this for every grid model (seconds). The paper then says: the bulk gives chi2(M_BH); the fast stars forbid M_BH < M_min.

## Checked and holds

- No double counting of note. Central HST rows are removed from the bulk. Gaia starts beyond 300". MUSE has 4 apertures at 10-30", a different velocity component. L/Lobs stays within 0.7%.
- "NOT CONVERGED" is harmless: gaps are 0.05-0.13.

## Not checked

- HB26 and Häberle+24 source tables; which v_LOS of star E is right (MUSE +28.9, NIRSpec +5.8).
- Orbit histograms (reads timed out; finding 3 rests on v_esc) and dithering; mock calibration.
- M_min with Paper 1 potentials (the table uses Grid v4 rows, tidally truncated).
- Faint central sample (median F606W = 21.2) against the F814W < 18.5 bulk.
