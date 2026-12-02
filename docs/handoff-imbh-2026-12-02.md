# Handoff: exact direct solver for the per-star likelihood (2026-12-02)

Branch `feature/fit-statistic` (veldist), commits bb498b9..5a05119 (5c57036 onward **not pushed**).
Previous handoff: `docs/handoff-imbh-2026-12-01.md`. Full numbers: TASKS.md entry
"2026-12-01 HST STATISTIC: SIMPLE EXACT LIKELIHOOD". Do not commit `docs/fast-star-term.md` (unpublished RVs).

## Decision so far

The HST statistic is the exact per-star extended-Poisson likelihood, maximised directly over the orbit weights.
It has no Laplace expansion, no re-expansion passes and no ridge. User requirement: simple, explainable, full
distribution (a moment chi2 was rejected).

    -2lnL = 2[ -sum_s ln p_s + sum_a (n_a/Ma_a) S_a ],   p_s = (1-f)(M h)_s + f S_a m_s/K2,   h = H w

The likelihood is convex in w. Sharpened star rows (stencil [-1/12, 7/6, -1/12]) are convex on their domain
{all p_s > 0}, which the solver enforces as +inf outside the domain with an interior-point barrier.

## Why the old statistic failed

- **The ridge (`ridge_lambda: 0.03`) caused the pass-2 blow-up.** With ridge 0 (unsharpened HST) the passes are
  monotone, 18458467 -> 18458068 -> 18458056, ending 52 above the direct optimum.
- The pass-2 step is uphill for HST at first order (d/dt +402 at 1e4, +327 at 3.2e4).
- The old sharpened HST Delta of -554 comes mostly from the sharpened rows evaluated at Laplace weights.
  Unsharpened rows at the same weights give +47.

## Direct solver: `experiments/fitstat/direct_exact.py`

- `capture CONFIG MODEL_DIR CACHE` hooks DYNAMITE (fork commit 6aa90a7) once per model.
  - It writes sparse H per aperture, the quadratic rows (mass, LVM) and meta. Cost: about 17 min, 28 GB, 14 GB on disk.
- `stars CONFIG CACHE TAG` builds the per-set star rows M.
- `eval` scores a weight vector; `solve` fits one; `--split` writes `hst_split`-compatible per-set output.
- Solve pipeline:
  1. L-BFGS-B on w = T u/sum u, with a gauge term, chunked restarts and a preconditioner refresh. It is skipped
     for sharpened rows.
  2. `barrier_newton`: log-barrier interior point with exact Hessian-vector CG.
     - The certificate F - F* <= n*mu gives an honest stopping point.
     - It searches for a feasible start, uses inexact CG and loose centring before the final mu, and sets mu0 from
       `--start-gap`.
- Gate: it reproduces `hst_split` per set to within 0.1 at both masses.
- Speed: about 2-5 s per objective+gradient with 6-8 threads. The working set gives no per-eval gain.
- Helpers:
  - `unsharpen_star_rows.py` (rows @ inv(sharpen); checked against the true pack to 1e-6);
  - `pass_files.py`;
  - `regrid_one.py` and `hst_split.py` changes for per-pass weights.

## Results (seed4243 pair, all sets unsharpened, f = 1e-3, certified optima)

| | 1e4 | 3.2e4 |
|---|---|---|
| F* | 18458004.18 | 18471695.74 |
| cross-start agreement | 3.7 | 1.9 |

Delta(3.2e4 - 1e4):

| Set | Delta |
|---|---|
| HST total | -9 |
| HST R<30" | -199 (-206 / -199 / -175 at f = 1e-4 / 1e-3 / 1e-2, so floor-stable) |
| HST outside 30" | about +190 (**fails as a null**: the models should agree there; nuisance mismatch suspected) |
| Gaia | +111 (no stars inside 30") |
| MUSE | +16 |
| LVM | -51 |

- The intrinsic mass rows differ by about 13.6k between the two models; this dominates F*. **The user has not
  yet confirmed that the mass errors are set as intended.**

## Sheppard bias (unsharpened rows)

- Toy with fitted weights and certified barrier fits (`work/sharp_domain_toy.py`), Delta = exact / unsharpened /
  sharpened:

  | Stars | Delta |
  |---|---|
  | 20k | +4.0 / -0.8 / -0.7 |
  | 50k | +0.7 / -0.1 / -0.4 |
  | 200k | -11.6 / -6.2 / -13.5 |

  At HST-like N, unsharpened rows lose about half the signal, while sharpened rows on their domain track exact.
- Along an M/L ray, unsharpened rows bias Upsilon by about 3%. Variance equalisation (`ml_stretch_alias.py
  stretch_eq`) does not fix it: the argmin is 0.960 against an exact 0.9775. Rejected.

## In flight

- Laptop watcher `experiments/fitstat/work/wait_and_launch.sh` (log `work/wait_and_launch.log`).
  - It polls the astronodes precheck (60 GB, 12 cores) on astro-node-12 every 10 min.
  - On GO it scp's `direct_exact.py` and launches `sh005b` and `sh008b`: the sharpened-row barrier solves,
    warm-started from the unsharpened optima `dx_00X_c.npz`.
- Every check has been NO-GO. Available memory was 196-312 GB, and the user's own specphot-models jobs count as
  "ours" at about 85-145 cores.
- The user said to let the node-12 jobs finish first.
- The log stops at 00:42 although the process is still alive, probably because the laptop slept. The
  ControlMaster was up at 08:23. If the log stays stale, restart the watcher (stop the old one first).
- Nothing of ours runs on the node.

## Next steps

1. When `sh005b`/`sh008b` finish:
   - copy `$W/split/*_dxs_p1.npz` to `work/split/`;
   - score them with `work/t1_score.py` (tag `dxs`);
   - compare Delta (total, R<30", outer) against the unsharpened `dxc` results (-9 / -199 / +190).
   This decides whether HST needs sharpened rows. The toy says yes at large N.
2. Explain the outer-HST +190 (a null region): check the nuisance parameters and the mass errors.
3. With approval, rerun on the direct solver:
   - the replica pairs (seed4244, logrp) to measure library noise on the new statistic;
   - the matched-M/L pair (m10_ml288 / m32_ml288).
4. Later:
   - a faster barrier (better preconditioner, working set inside Newton);
   - a physical per-aperture field-star floor f instead of a fixed 1e-3;
   - the overlap with the fast-star term;
   - applying the same solver to Gaia and MUSE (already included; only HST dominates).

## Open questions put to the user

- Are the intrinsic mass-row errors intended (they give the 13.6k F difference)?
- M/L work: rebuild libraries on finer cells (expensive), or use sharpened rows on their domain (the current plan)?
- Inner orbit sampling and fast stars: a wider grid, a physical background, regularisation.

## Node layout (`W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat`)

- `$W/proto/`:
  - scripts;
  - caches `cache_005_s4243b`, `cache_008_s4243` (14 GB each);
  - solutions `dx_00X_c.npz` (converged, unsharpened);
  - outputs of the pending sharpened solves, `sharp_00X.npz`.
- `$W/prod/input/NGC5139_perstar_xeast_us/`: the unsharpened Gaia/MUSE/HST packs.
- `$W/noise/*/config_dx.yaml`: the capture configs.
- Precheck script: `~/.agents/skills/astronodes/scripts/precheck.sh`. The old `~/.claude/skills/astro-node-12`
  path is gone, and a guard that silently passed on the missing path once launched jobs around a NO-GO.
- The node has no numpyro, so scripts load `fitstat.py` with importlib.
