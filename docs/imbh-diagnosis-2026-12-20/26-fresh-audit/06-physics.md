# 26/06 Physics of the inference (independent audit, 2026-12-24)

## 1. Verdict

"3e4 Msun excluded, 2e4 nearly" is **not justified as a general statement**; it holds only for black holes added to three remnant shapes with the dark mass inside 100" and the cluster shape of the no-black-hole model kept fixed.
The "no black hole" model that wins is not free of central mass: it holds a 1.6e4 Msun lump 0.13 pc wide, left over from a simulation that had a ~5e4 black hole, and the project's own tests A10 and B15 say the binned stars cannot tell such a lump from a black hole.
What the data support is a total dark mass inside about 20" (0.5 pc) of roughly 1.5-3e4 Msun; its split into black hole and remnants is an assumption, not a result.

Labels: **[run]** = I computed it or read it from raw logs/files. **[paper]** = read in the paper itself. **[reasoned]** = argument only.

## 2. Findings, worst first

### F1. The winning "no black hole" model contains a compact central lump (breaks a conclusion; confidence high)
- *Attacked:* doc 23 line 15 and doc 25 lines 328, 338-353 ("the CMC profile, without a black hole, fits the centre"; "2.7e4 spread out").
- *Evidence [run]*, a5_lib35/part0/rows.json, mge_sbh_cmc5e3.ecsv, jeans06b.log:
  - The template holds 4.68e4 Msun. The null uses it x 6.52 in mass and x 1.45 in size: 3.05e5 Msun.
  - Its innermost Gaussian has 1.63e4 Msun with sigma 5.0" = 0.13 pc. It supplies 12.1e3 of the 13.9e3 Msun inside 10" and 16.3e3 of the 27.1e3 inside 20".
  - Remnants inside 3 / 7.5 / 10 / 20 / 100": 0.09 / 0.86 / 1.39 / 2.71 / 12.4e4 Msun. So "spread out" is wrong: 60% of the 20" mass is the lump.
- *Contradiction inside the project:* A10 (doc 24 line 122): a black hole and a 0.05 pc cluster of equal mass differ by -0.3 +- 2.1 in D, a 0.20 pc one by -9.5 +- 7.6. B15 (doc 24 line 195): this very null against cored remnants + 2.0e4 of black hole differs by 1.7-1.9. A 1.6e4 black hole in place of the lump should therefore be allowed. It was never fitted to the real data.
- Doc 24 (origin of the template) already calls the null "not a physical model without one". Doc 25 line 330 repeats it in one line; the summary in doc 23 does not carry it into the limit.
- *Effect:* R2-9 adds a black hole **on top of** a lump that already does its job. The mass inside 20" goes 2.7 -> 4.3 -> 5.1e4 for 0 / 2e4 / 3e4. D = 20-25 and 36-39 measure too much total mass, not "no black hole".
- *Decisive test (one library, 2 fits):* null remnants without the innermost Gaussian + a 1.63e4 black hole, new density, M/L 2.2 and 2.3. D(swap) - D(null) <= 5 at both eta centres: a black hole of 1.6e4 is allowed and the "nearly excluded" text goes. >= 16: my finding is dead.

### F2. The comparison that matters most is missing from the set (breaks the general form of the limit; confidence high)
- *Attacked:* theory (a) of R2-9, "no black hole of 2e4 or more hides behind the choice of core" (doc 25 line 336 ff., a5_library.py:85-93).
- The new-density set has only: 40" cores, the CMC shape, and the CMC shape 1.5 x wider, which keeps the lump. **No 60" or 90" core with a black hole was run with the new density** [run: list of libraries a5_lib33 to a5_lib40]. Wide cores are what remnants without a black-hole cusp look like (doc 09: Plummer 90-110"), and they are what a black hole would sit in.
- With the old density those cores *want* a black hole (doc 25, R1-3 table, centre 0 / -0.075): 60" core D = 11.2 / 14.0 without, **4.5 / 4.1 with 1.5e4**, 17.6 / 14.2 with 3e4; 92" core 23.0 / 25.6 without, 11.0 / 11.2 with 1.5e4, 17.1 / 15.4 with 2.7e4.
- *Fix:* new density, cores of 60" (2.0e5) and 90" (2.5e5), black hole 0 / 1.5e4 / 3e4, M/L 2.2 and 2.4: 12 fits. If the best 1.5e4 model is within 5 of the lowest D, it is allowed; if the best 3e4 model is still >= 16 above, "3e4 excluded" may be stated for all remnant shapes.

### F3. Keeping the mass inside 100" fixed is the wrong rule (weakens; confidence medium-high)
- 100" is not where the central stars measure mass; by the project's own B11 that is ~20". Every black hole model therefore starts with a wrong mass at 20", and only a free fit of remnant mass, size and M/L could repair it.
- The one model that keeps the 20" mass (a5_lib33:8, 2e4 + 0.75e5, 2.67e4 inside 20") was run at a single M/L, 2.4, and misfits all data by +490. The same series shows how far that is from tuned [run, r2_8_read.log]: for the 1.0e5 core D falls 97 -> 66 -> 45 and all data 1130 -> 447 -> 126 over M/L 2.3 -> 2.5. Its D = 26 cannot be used as evidence, but doc 25 line 328 uses it.
- *Fix:* for each black hole mass, fit M/L, remnant mass and remnant size, then compare the minima (a profile). A parabola through ~8 fits per mass is enough.

### F4. Shape and remnants were tuned without a black hole (weakens; confidence medium)
- The null's shape (q, p, u), remnant mass and size are those of a grid model selected at M_BH = 165. Black hole models inherit them, which can only hurt them.
- In the grid where all of these were free, the lowest kinematic chi2 on the bright sample was in the class 2e4-3e4, by 131 over the class <= 1e3 (doc 23, table of item 5; old statistic, not a detection, and only M/L < 2.36 models did it).
- Against my own point: the 3.9e4 model at *its own* tuned shape is still bad, D = 44-46 at its best M/L (r4_read_real.log). So 3.9e4 inside CMC-shaped remnants looks safely excluded.
- *Test:* refit 0, 1.5e4 and 3e4 at the shape of a 2e4-3e4 grid model. Pass if D(3e4) - D(0) stays >= 16.

### F5. D differences of ~10 come from modelling choices, but the limits are 5 and 16 (weakens; confidence high)
- D(2e4) - D(0) in the 40" core: +5.6 / +2.3 (old density, seven start grids, doc 23) against +6.5 to +7.2 / +3.2 to +4.0 (new density) [run, logs], and +15.9 / +14.1 once the reference becomes the CMC shape. The step from "allowed" to "nearly excluded" is **the change of reference shape** (~10), not new evidence about black holes.
- The best shape for 2e4 has one start grid only. The null's lowest D is at M/L 2.2, the edge of its scan, where all data are worse by 181: centre and outer data disagree in every model.
- *Fix:* quote 2e4 as "allowed or disfavoured depending on the remnant profile".

### F6. The lump is not physically plausible without a black hole (weakens the null; confidence medium-high)
- *Age [run, isolated-cluster formula]:* half-mass radius 0.20 pc, central density 4.4e5 Msun/pc3, half-mass relaxation time 0.27 / 0.47 / 3.2 Myr for objects of 20 / 10 / 1 Msun. It would expand or dissolve in far less than 12 Gyr. Remnants of the whole cluster could feed it, but balanced evolution makes such a population wide, not cusped [reasoned].
- *Published masses:*

| source | dark mass | null model at the same radius |
|---|---|---|
| Zocchi+19 best fit, inside 0.2 pc [paper] | ~1.4e3 | 8.6e3 (6 x more) |
| Banares-Hernandez+25, Plummer 2.65e5, 1.88 pc (2.20e5, 1.59 pc without pulsars) [paper; mass inside 0.5 pc is my arithmetic] | 5-7e3 inside ~0.5 pc | 2.7e4 (4-5 x more) |
| same, inside 100" (2.7 pc) | ~1.4e5 | 1.24e5 (agrees) |
| van der Marel & Anderson 10 [paper] | black hole 8.7 +- 2.9e3 (cusp models), <= 1.8e4 at 3 sigma; or a dark cluster <= 0.16 pc | lump 1.6e4, 0.13 pc |

- So the *amount* of remnants is normal and the *concentration* is not. 2.7e4 inside 0.5 pc is fine as a total dark mass; it is not realistic for remnants alone.

### F7. The limit must be set against the published fast-star masses (weakens; confidence high that it is missing)
- Henault-Brunet+26 (arXiv:2612.05975 [paper]): 4.5 (+1.2, -0.7)e4, > 3.2e4 at 99%, assuming the stars are bound to the black hole alone. Goold+26 (arXiv:2612.17784 [abstract and web version]): >= 1.66 (+0.40, -0.16)e4 from ten stars.
- Doc 23's answer gives only our own re-derived 1.2-2.8e4. "3e4 excluded" contradicts the first paper's 99% limit; "2e4 nearly excluded" squeezes the second. Paper 1 cannot leave this unsaid. F1-F3 show there is no need for a conflict: ~1.5-2.5e4 of black hole in wide remnants fits the 20" mass, the old-density fits and Goold+26.
- The scored stars hold none faster than 62 km/s (doc 25, R1-1), so D contains no fast-star information at all. State it.
- Goold+26 also give a line-of-sight dispersion of 22.7 (+1.9, -1.7) km/s for 102 stars inside 3": independent central data that no model has been compared with.

### F8. Cosmetic
- "The halo is held fixed" (doc 25 line 356): there is none; config_draft.yaml has contributes_to_potential: false for the halo.
- "CMC-shaped remnants" hides the factors 6.5 and 1.45. Suggested name: "scaled black-hole cusp".

## 3. Attacked and not broken, and one check of mine that failed

- **The numbers.** The R2-9 and R2-8 tables match the raw logs. The masses inside 20" from potfile.py agree with my own calculation.
- **M/L gradient inside 20".** Stars hold only 1.5-1.7e3 Msun there, so even +50% adds < 1e3. A gradient cannot fake or hide 1e4 *directly*. It can act through the mass at 50-200", like remnant size; not tested.
- **Distance.** At fixed proper motions mass goes as distance cubed: 5494 +- 61 pc gives +- 3.3%, < 1e3 Msun. Not a loophole.
- **Centre.** Moving it by 1" in four directions left the order of black hole masses in my simple fits unchanged.
- **3.9e4 or more in CMC-shaped remnants:** excluded in every version I looked at (see F4).
- **Independent spherical Jeans fit: FAILED its calibration, so I do not use it as evidence for any black hole mass.** HST second moments in 15 rings, anisotropy, M/L, remnant mass and size free.
  - In the authors' setup it gives the same direction (3e4 worse than none by 15-24 inside 100"). With remnants free, that penalty disappears, and wide cores even prefer 2-3e4.
  - But at fixed M/L it does not rank 28 of the project's orbit models as D does: rank correlation 0.31, scatter 22 (jeans06c.log). It is spherical and wants M/L ~0.2 higher. Either it misses the flattening and rotation, or D is driven by something other than the dispersion profile.
  - The next step, one common factor on the predicted dispersion with a leave-one-out test, is written (jeans06d.py, seconds to run) but not run: the node connection dropped. If the rank correlation stays < 0.8, throw the check away.
  - One result does not rest on that ranking: swapping the lump for a 1.63e4 black hole changes this fit by only -0.6 to -3.6, because the two potentials are nearly equal outside 10". It agrees with A10.

## 4. Simplifications

1. **Report M(<20") as the central result** and drop the black hole limit per core shape. Check: the lowest-D model of every remnant family gives M(<20") within +-40% (B11's own range).
2. **Two remnant shapes instead of five:** one wide core (60-90") and the scaled cusp *without* its innermost Gaussian, both with a free black hole. The lump is then not needed as a separate family. Check: F1's swap test, |D| <= 5.
3. **Replace the fixed-100" rule by a free fit** (F3). It removes the hand-computed mass scalings in a5_library.py:79-93. Check: at the old settings it returns the old D within orbit noise (~3).
4. Stop the 40" + black hole series: its M/L and mass scans cannot answer the question (F2).

## 5. Fair statements for Paper 1

- "The HST stars inside 30" require a dark mass of about 1.5-3e4 Msun within 0.5 pc. This is roughly 2-5 times what published models with extended remnants alone contain there."
- "The binned stars cannot say whether this mass is a black hole or a cluster smaller than ~0.2 pc."
- "A black hole of >= 3.9e4 Msun inside remnants shaped like the CMC model is excluded." For 3e4: only "disfavoured for the remnant profiles tested", until F2 is run.
- "Compactness, and so the case for a black hole, comes from the fast stars", with both 2026 papers cited and their assumptions named.
- Do not write: "no black hole is needed", "2e4 is nearly excluded", or "a CMC remnant cluster without a black hole fits".

## 6. Not checked

- No new orbit model was run; F1 and F2 rest on the project's own tests, on mass arithmetic, and on what is missing from the set.
- The scorer, covariance, solver and star selection (other auditors). MUSE, RVS and Gaia were not used in my fits.
- Free cluster shape, viewing angles and rotation with the new density (F4 is reasoned plus the old grid). Binaries: expected to be small for proper motions [reasoned], not tested.
- The mass of remnants inside 0.5 pc in the CMC run itself, and whether a feeding cluster could sustain the lump.
- Scripts and logs: $N/tmp/audit26/06-physics/ (jeans06, 06b, 06c). jeans06d.py exists only in this session's scratch folder: /private/tmp/claude-397689092/s/737329595387/scratchpad/jeans06d.py
- Node use: one check ran with a 40 GB virtual-memory cap instead of 20 GB (real use not measured). When the shared connection was full, ssh once tried a normal login by itself and was refused; I blocked that afterwards.
