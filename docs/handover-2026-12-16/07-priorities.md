# 07 — Priority list and rule conflicts (2026-12-16)

## A. Rules that look out of date (user decided differently in the Gemini sessions — confirm each)
| # | rule as recorded (memory/CLAUDE.md) | what the user said in the Gemini session | proposed new rule |
|---|---|---|---|
| A1 | DYNAMITE production config = node gprun/prod (legacy code) | 12-14 07:23 "yes go: Option A — switch to dynamite-turbo v3 + Active-GP BAPE now" | production code = dynamite-turbo (pjs902/dynamite feature/turbo-round), config = dr4std/grid |
| A2 | Paper 1 = standard veldist + DYNAMITE chi2 on a grid; no GP/sampler layer | 12-13 21:08 "build the pipeline for this optimal inference pipeline"; 12-14 approved Active-GP BAPE | paper-1 inference = grid + GP surrogate (posterior widths still need a principled temperature, see B4) |
| A3 | Simplicity: constant M/L | 12-16 04:55 "Option B is what is often done in the literature"; 04:48 any M/L(r) must be physically motivated | Option-B mass-segregation M/L is a candidate for the next grid, constant M/L nested at alpha=0 |
| A4 | Fix the model, avoid new machinery | 12-15 19:03 "we want to fix all of these" (4 referee issues); 12-16 00:15 "fix everything, properly, no bandaids"; 16:05 "all of these ideas are good… need a ton of testing" | a next grid (v2) is sanctioned, contents decided by A/B tests |
| A5 | Dataset weights: none | 12-16 14:25 Pareto "not standard… only if very well motivated"; 14:50 "very interested" in 1/N_corr | no ad hoc weights; 1/N_corr only if derived and tested |
| A6 | (new) | 12-15 10:55 "we don't have DM in these models, we shouldn't"; 12-12 HST and LVM psf = 0; 12-15 paper: "don't call it turbo" | record as rules |
| A7 | Never commit unpublished fast-star RVs | 12-16 (here) paper published, push everything | done (memory + CLAUDE.md updated) |
| A8 | Paper 1 must solve M/L rescaling (12-08) | 12-09 reuse parked; current grids sample ml directly | drop the 12-08 line |

## B. Must fix — things that are wrong now
1. **Paper 1 states things that are false or unsupported** (05-papers.md): Gaia×10 "leaves HST intact" (HST χ² +14%); σ_MC≈592 (no source; 370 adopted); χ² shares from the wrong model; surrogate called "calibrated" (≈2× too wide); 38× retry drop credited to the wrong change; anti-IMBH chaos-bias claim in the abstract (one fixed-shape sweep); Jeans "virial wall" (no source); q′=0.766 presented as measured (it is the MGE 40° floor); archive file claims "verbatim" but is a stub. All 20 figures are Nov 16–23 DR3 versions under DR4 captions.
2. ~~chi2_ext `+=` bug in the grid~~ **checked 12-16: no row affected** (08-grid-integrity.md: only iterations 0–1, 18 rows, ran on dynamite-6aa90a7; the buggy block never executed; all 184 table chi2 values are bit-identical to each model's orbit_weights.ecsv). Bug fixed on all branches anyway.
3. **Ranking is inside realisation noise** (08-grid-integrity.md): legacy vs new code is not the issue (top 20 all new code; best legacy row rank 70). But one model run with 5 seeds gives kinchi2 SD 3.0k (range 7.7k) > top-10 spread 2.8k; an M/L change of 1e-6 moves kinchi2 3.5–4k (chaotic sensitivity). The current best model is best in only 18% of noise draws. Rerun of top 5 × 2 new seeds + reproduction prepared in W/dr4std/rerun_top/ (~110 core-h). Also: dr4std/grid/config.yaml still points at the legacy Fortran — repoint before any restart; grid LVM PSF is 1.0″ (rule: 0) — fix in the next grid.
4. **Posterior widths are set by a temperature T≈1000–3000**, not by the data (and Gemini's own audit: T=2000 erases the LOS datasets; GP noise collapse 35 vs ~880). The M_BH posterior (24.2k; 16.4k kinematics-only; centre choice moves it ~50%) cannot be quoted as calibrated.
5. **A/B study control is not a reproduction**: benchmark solved with rho=0.1, tol=5e-8 (optimal, 4,005 iters); A/B control uses rho=0.3, tol=1e-7 and hits the 4,500 cap unconverged. Variants are comparable among themselves only if converged; the "reproduce bench_01" gate fails by construction.
6. **Grid-v2 benchmark numbers**: config header claims (ADMM "verified optimal", "0.4% shell") are contradicted by its own audit JSON; the `hst_ap9_sb_ratio 0.15` is an indexing bug (run_grid_v2_benchmark.py:332); one benchmark model unconverged.
7. **Kamann prototype omits L_weights** (5–9% error per Gemini's own audit) — its +13k/+25k worse results are not a clean test.
8. **TASKS.md** contradicts itself (M/L rescaling) and mixes paper 1 / paper 2 / other projects; docs/ml-reuse-investigation.md A′ table has an impossible entry.
9. **Node state**: node veldist checkout stale (bb498b9); node dynamite-fitstat lacks the replica-tolerance fix.

## C. Improvements (after B)
- Paper simplicity: engineering → one short appendix; method = histograms + χ² + grid/surrogate; regenerate every figure from the final grid.
- LVM error model: add stellar shot noise (5.4 km/s/√N_stars) — brings χ²/pt to ≈1 (verified by Gemini's stage 0; re-check).
- Plotting: ellipticity-aware maps (isophote-aligned components, coordinate-free dispersion), fix rotate_pm_histogram +/X aliasing, log-r orbit occupancy plot.
- Orbit grid: logrmin −0.5 wastes ~47% of orbits inside 18″ (P4); ADMM conditioning (P2 regulariser converges, control does not).
- Delete dead exact-equality code in direct_exact.py; simplify ab_scorecard.py; remove rcParams from three plot scripts.
- Clean worktrees once confirmed (veldist agent worktree, dynamite-pm-recentre) — both clean and pushed.

## D. Future work
Grid v2 launch (after A/B), 1/N_corr weighting, Option-B M/L in the grid, exact per-star likelihood (paper 2), HST add-back covariance, turbo v4 (DPRKN8 not bit-exact), pocoMC direct sampling, elliptical add-back for HST.
