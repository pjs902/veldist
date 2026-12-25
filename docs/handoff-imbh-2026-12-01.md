# Handoff: kinematic M_IMBH profile, statistic systematic (2026-12-01)

Branch `feature/fit-statistic` (veldist). Detailed numbers: TASKS.md entry "2026-11-27 LIBRARY NOISE + STATISTIC
SYSTEMATIC" and its dated follow-ups. Independent review: `docs/imbh-statistic-review-2026-11-28.md`.
Earlier status: `docs/imbh-status-2026-11-26.md`. Do not commit `docs/fast-star-term.md` (unpublished RVs).

## Where it stands

- **The old verdict is withdrawn.** The "~8 sigma preference for 1e4" (stage-3 ranking, GP profile, gold verdict)
  rests on the reported DYNAMITE statistic: the offset-free Laplace statistic about the DATA h0, at weights from
  one re-expansion about the model (`pm_laplace_reexpand: 1`, floor 1e-3). At about one star per velocity cell
  (HST, Gaia) the Laplace approximation is in the wrong regime. Against the exact per-star likelihood it carries a
  stable bias of about 800 against 3.2e4 in HST (838 seed pair, 777 logrp pair).
- **Exact statistic** (floored, f = 1e-3, true per-star kernel mass), Delta(3.2e4 - 1e4) at pass-1 weights:
  - HST: -554 / -561 (two random seeds), -292 (radial grid shifted, logrp).
  - Gaia: +20 to +57. MUSE: within +-15. LVM (chi2): about -50 to -60.
  - Combined, HST+Gaia+MUSE, seed4243: -527.
  - The sign always favours 3.2e4; the size is not stable. It is about 1.5-2 sigma once coherent library noise
    and aperture-block correlation are counted.
- **Convergence:** a second, undamped re-expansion pass makes both models much worse (floored exact HST +5400 /
  +4800; p<=0 stars 167/165 -> 417/334). Scanning the step between pass-1 and pass-2 weights (`work/t_scan.py`)
  gives t* = 0 for both models, so pass 1 is best along that direction and a damped line search on it gains
  nothing. Newly zeroed stars explain about half of the pass-2 damage. Pass 1 is not proven to be the exact
  optimum.
- **Floor:** the exact Delta changes by a factor 2-3 between f = 1e-4 and 1e-2. The review suggests fixing f per
  aperture from the field-star density (as in the fast-star term) instead of scanning it.

## Stochasticity (user question: is a larger grid safe?)

- **Random seed:** small. Reported statistic sd about 10 at 1e4, about 30 at 3.2e4; exact Delta of the two seed
  pairs agrees within about 10. Small next to nuisance effects (500-2000).
- **Radial orbit grid (logrp):** a systematic, not noise. It moves 1e4 by -20 but 3.2e4 by +230 (Laplace), and
  the exact HST Delta from -555 to -292. It is the size of the M signal.
- **Answer given:** a larger grid is safe from seed noise, provided (1) the radial range is fixed, with one
  convergence library (more extended inner range) checking it resolves the sphere of influence of the largest M;
  (2) models are scored on the exact statistic (`hst_split.py`, about 10 min each), not the reported chi2;
  (3) M differences below about 300 are treated as unresolved. Based on 2-3 libraries per mass.

## Nuisance re-tunes (reported Laplace statistic, pass 1, one library each)

| Model | Total | HST | Gaia | MUSE | LVM |
|---|---|---|---|---|---|
| 1e4, ml 2.93 (4 libraries) | 13670-13697 | 10028-10063 | 1356-1387 | ~510 | 1742-1765 |
| 1e4, ml 2.88 (`m10_ml288`) | 13645.0 | 9917.7 | 1395.6 | 487.0 | 1844.7 |
| 3.2e4, ml 2.93 (4 libraries) | 13940-14206 | 10261-10528 | 1442-1454 | ~532 | 1692-1702 |
| 3.2e4, ml 2.88 (`m32_ml288`) | 13490.4 | 9818.5 | 1393.2 | 505.2 | 1773.5 |
| 3.2e4, mscale 0.80 | 13747.6 | 10122.4 | 1385.6 | 522.7 | 1716.8 |
| 3.2e4, rscale 0.70 | 13997.6 | 10343.9 | 1425.3 | 532.7 | 1695.7 |

At matched M/L 2.88, 3.2e4 beats 1e4 by 155 even on the Laplace statistic, which is biased against it. None of
the re-tunes has been scored on the exact statistic yet.

## Next steps

1. Run `hst_split.py` on `m10_ml288` and the three `m32_*` re-tunes, and score them with `floor_exact.py` against
   each other (matched M/L pair first).
2. Choose the radial range: one 3.2e4 library at a more extended inner `logrmin`, compared with seed and logrp.
3. Fix the floor from the field-star density; check that the stars driving the exact Delta do not overlap the
   fast-star selection.
4. Headline: paired Delta inside 20-30" with replica-scatter errors; outer Delta as a null test; add fast-star
   term (a) once the overlap check passes. Term (b) waits on Goold's final RV table.
5. Paper: hold. Likely framing is an interval (kinematics do not separate 1e4 from 3.2e4 beyond about 2 sigma;
   fast stars set the lower bound). Drop the GP profile and the gold verdict.

## Files and paths

- Node: `W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat`. Launch via `$W/launch.sh NAME` (commands
  on stdin), logs `$W/logs/NAME.{log,exit}`; precheck before each launch (separate command). Python
  `$W/../ENV_mkl/bin/python`, `PYTHONPATH=$W/dynamite-6aa90a7`; job files must `git fetch/checkout` the branch.
- Results: noise replicas and re-tunes `$W/noise/*/result.npz` (re-tunes in `$W/noise/m10_ml288`, `m32_ml288`,
  `m32_msc080`, `m32_rsc070`); pass-2 `$W/noise/orblib_007_00{5_seed4243b,8_seed4243}/result_re2.npz`; splits
  `$W/split/*.npz` (local copies in `experiments/fitstat/work/split/`).
- Scripts (committed, `experiments/fitstat/`): `hst_split.py` (per-aperture / per-star split, about 10 min per
  model), `split_compare.py`, `gp_argmin.py`, `retune_setup.py`, `noise_setup.sh`.
- Local, gitignored (`experiments/fitstat/work/`): `floor_exact.py`, `t_scan.py`, `retune_job.sh` (job generator:
  `bash retune_job.sh SRC_MLDIR NAME NEW_MLDIR KEY=VAL | ssh astro-node-12 '$W/launch.sh retune_NAME'`).
- Nothing is running on the node for this project.
