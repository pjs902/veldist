# 12 — Launch plan and DYNAMITE fix list (2026-12-16)

All scripts are prepared on the node, none launched. Every node currently fails the precheck (loads 11: ~500/192, 12: ~470/192, 13: ~220/192, 10: 131/96).

## Wave 1 — cheap and decisive (~1 node-hour total; can share one node)
| test | dir | footprint | decides |
|---|---|---|---|
| solver A (16-thread units) | audit_turbo/weight_solving | 16 c, 3 min | thread safety of new kernels |
| solver B1 (prod NNLS on legacy R1 library) + B2 | audit_turbo/weight_solving | 16 c, 52 GB, 20–45 min | production solver == legacy on a real library |
| integration T2 (force probe) | audit_turbo/orbit_potential | 1 c, 5–8 min | force error both codes |
| integration T1 (per-orbit compare) | audit_turbo/orbit_potential | 32 c, 5 GB, 20–40 min | orbit-level equivalence |
| pipeline T2, T3, T5 | audit_turbo/pipeline | 1–8 c, ≤12 GB, ≤30 min each | light-only density, IC determinism vs threads, streaming readers |

## Wave 2 — noise and convergence (~1 node-day)
| test | footprint | decides |
|---|---|---|
| solver C (ADMM KKT on 8 stored prod models) | ≤60 GB, 2–3 h | production solves converged |
| rerun_top (top 5 × 2 seeds + reproduce best 553,257.75) merged with pipeline T4 (24/4 chunk layout) | 64 c, ~110 core-h, ~75 GB | seed noise at the optimum; reproducibility; RNG/chunk effect on kinchi2 |
| integration T3 (legacy vs new as distributions, 8 × 32 c) | 7–9 h, 60–75 GB per solve, ≤2 at once | old-vs-new systematic |

## Wave 3 — science (after waves 1–2 pass and the fixes below are in)
audit_reg (regulariser × mass rows on the fixed-geometry pair, ~160 GB), κ calibration on 6 production models (60 GB, 46 min each), 12–24 low-M_BH models (8 CPU-h each), then Grid v2.

## DYNAMITE fixes (branch after feature/turbo-round-lint lands)
1. Fortran random_gauss: reset state per orbit (chunk invariance; ~5 lines) — pipeline audit main finding.
2. LVM PSF = 0 in the next grid (user rule; also removes the RNG chunk dependence).
3. Directory reuse: IC check must include the potential; refuse stale merged files; merge_files must fail on short writes; atomic all_models saves; build locks with host+pid.
4. Record ADMM status/iterations in each model's weights file; do not disable WARNING logging.
5. Block float32 solver options (NaN chi2); make dsyrk calls use their return value; bounds checks in C kernels; Fortran `stop` paths must exit non-zero.
6. qgrid_light_only stays for grid runs; re-integrate the final selected models with it off for β(r)/intrinsic figures.
7. Repoint dr4std/grid/config.yaml away from legacy Fortran.

## Results (UTC)
- 2026-12-16 23:00 solver A, 16 threads: 39 PASS / 0 FAIL (all ≤1.7e-15 vs numpy and legacy).
- 2026-12-16 23:24 **solver B1 PASS**: production NNLS on legacy R1 library orblib_001_001/ml02.66: max|Δw| 1.3e-14, identical support (12,968 orbits), Δchi2 −3e-8, Δkinchi2 −4e-8; ADMM optimal in 463 iterations. Closes weight-solving F1.
- 2026-12-16 23:24 solver C (first model, best grid model orblib_012_002): KKT gap_sc 4.5e-9 → converged (F2, 1 of 8).
- 23:00 **pipeline T2 PASS** (qgrid_light_only density bit-identical, 24 orbits × tube/box; losvd/pm identical), **T3 PASS** (begin.dat/beginbox.dat identical across 1/8/16 threads and equal to production), **T5 PASS** (streaming qgrid and pm readers bit-equal to the Python reference on 1.8–8.4 GB production files).
- 23:28–23:35 solver C: models 2–3 converged (gap_sc 2.3e-9, 1.4e-9).
- integration T2 force probe: legacy half segfaults (also with ulimit -s unlimited) — being debugged; T1 waits on it.
- 23:49 integration T2: production force error ~1e-7 at all radii (legacy 1e-4–2e-4); T1: code/phase ratios >>1 in mid-energy box shells (coherent-bias losvd 12.3) — systematic per-orbit change, interpretation pending (auditor resumed).
- 23:56 **rerun_top determinism control PASS**: best model rebuilt from scratch at seed 4242 reproduces grid kinchi2 553,257.75 exactly (d_kin +0.00) in 45.7 min. (Traceback in log = harmless multiprocess tmp cleanup on GPFS.)
- 23:57 solver C: 6 of 8 converged (orblib_012_011 gap 2.4e-9).
- 00:05 solver C: 7 of 8 converged (orblib_011_007 gap 1.8e-10).
- 00:10 **T3 control PASS**: t3_best_v4242 reproduces the grid entry exactly (d_kin +0.0).
- 00:10 **T1x verdict**: against a proper trajectory-noise baseline (tolerance perturbed 1e-5→0.98e-5) the legacy→production difference is only 1.3× noise per bundle (coherent 1.5–1.9×). Swapping the potential alone reproduces it fully (POT_Lint/CODE 1.0); the integrator/tolerance-inheritance change is at noise level (INH/NOISE 0.95–1.01). So the whole code difference is the potential table, i.e. the 1000× more accurate interpolation. The earlier ratios of 12 were relative to a sampling-only baseline.
- 00:15 solver C complete: 8 of 8 production solves converged (KKT gap 1.8e-10 to 1.5e-8). F2 closed.
- 00:15 A/B scorecards: IMBH Δχ² (100−2e4) invariant to regulariser (11,585–11,709); see 11-regularisation-imbh.md.
- 00:40 **fix 1 (feature/turbo-fixes 2ea7bb6) PASS**: chunked == monolithic for tube and box libraries at PSF 1.0 and 0; at PSF 0 the fixed exe is byte-identical to the production exe.
- 01:20 **rerun_top seed 4243 (top 5 models)**: d_kin = +237, −329, +214, −110, −1 vs the grid's seed 4242 → SD of the difference 236 (σ_mc per model ≈ 167). Far smaller than the ~3k measured earlier off the optimum (m06 / low-q model). If seed 4244 confirms, the top-5 ranking (spread 2.1k) is meaningful after all. 08-grid-integrity's "best model only 18%" conclusion used σ≈3k and needs revisiting.

## Overnight results (2026-12-17, UTC)
- **rerun_top complete.** d_kin vs the grid's seed-4242 value: 012_002 +237/+476/+879 (seeds 4243/4244/4245); 007_001 −329/−477; 013_010 +214/+79; 011_003 −110/−123; 007_003 −1/−18. Pooled per-model σ_mc (seed-only) ≈ 210; largest at the best model (SD ≈ 375 over 4 seeds).
- **ps_replicas (seed + M/L×(1±1e-6))**: best model d_kin +449, −79 (plus exact reproduction at 4242); 5.5k model +63; 55.8k model +139. So M/L-perturbed realisations scatter at the same level, σ_mc ≈ 200–300 — not the ~3–4k seen at the low-q model off the optimum. 4 of 9 replicas did not print DONE (check logs).
- **κ (6 production models, exact per-star −2lnL vs diagonal χ²)**: total slope κ ≈ 6.0 (HST 4.8, MUSE 6.4). **Gaia PM: diagonal χ² varies by 12.6k across the 6 models while the exact −2lnL varies by only 529 and with the opposite sign (slope −0.6)** — the Gaia diagonal-χ² differences are not supported by the exact likelihood.
- Implication: with σ_mc ≈ 250 and κ ≈ 6, the top-5 ranking (spread 2.1k diag ≈ 350 in exact units) is resolved, and 08-grid-integrity's "best only 18%" conclusion is superseded.

## lowmbh batch A (2026-12-17 05:10 UTC) — kinchi2 vs M_BH at fixed geometry (diagonal χ²; grid best 553,257.75)
| geometry | grid point | 3.2k | 4.0k | 5.0k | 6.3k | 7.9k | 10k |
|---|---|---|---|---|---|---|---|
| 012_002 (q 0.59, mscale 1.97, rscale 0.55) | 553,258 at M_BH 16.5k | 552,363 | 552,264 | 552,186 | **551,740** | 552,276 | 552,474 |
| 007_001 (q 0.47, mscale 1.96, rscale 0.72) | 554,663 at M_BH 12.3k | **550,606** | 551,059 | 551,237 | 552,153 | 552,397 | 554,067 |
- At both geometries the kinematics prefer M_BH ≤ 6k over the grid's 12–17k: Δ ≈ −1.5k (012_002) and −4.1k (007_001, still falling at the 3.2k prior floor). With σ_mc ≈ 250 and κ ≈ 6 these are ≈ 0.25k and 0.7k in exact −2lnL — significant.
- The new overall kinematic minimum (550,606) is at M_BH = 3.2k, the prior floor, with the sBH at the top of its (too narrow) prior. Consistent with sBH–IMBH trade: central dark mass wants to be in the sBH component, not the IMBH.
- The fast stars exclude M_BH < 10k (log P(bound) −6 to −340): kinematics and fast stars are in tension under the current sBH prior.
- The GP's pre-registered prediction at 007_001 (dy ≈ 0 to +1.3k for 5–10k) was too high by 2–3k: the surrogate did not see this low-mass valley (no turbo models there because of the hard escape cut).

## v3_cells (production-v3 on the B1 library, 2026-12-17)
| run | wall s | Gram s | ADMM it | result |
|---|---|---|---|---|
| base (turbo-fixes) | 2027 / 1592 (repeat) | 1716 / 1352 | 463 | reproduces itself bitwise |
| v3 (speed-ups, polish off) | 1367 | 1133 | 463 | Gram/rhs and weights **identical** to base |
| v3 + direct finish (gap 1e-6) | 1269 | 1065 | 170 | max|Δw| 1.5e-13, same 12,968-orbit support, Δchi2 −8e-7 |
- v3 is exact and ~15–35% faster per solve; the direct finish cuts ADMM iterations 463 → 170. The Gram build (~1100 s) now dominates; KL and Option-B cells still running.

## lowmbh batch B + first κ posterior (2026-12-17 ~06:25 UTC)
- Batch B (12 Sobol points, M_BH 3.6–9.5k, geometry spread over the top-10 range): kinchi2 556,415–574,611, all worse than the grid best (553,258). The low-M_BH valley exists at the two best geometries (batch A), not across the box — geometry/sBH matter more than M_BH.
- posterior_kappa.py, kinematics only (escape off), κ = 6.0 (measured), σ_mc = 250, 156 models (132 turbo + 24 lowmbh): GP-mean minimum Δ = −3.9k at log M_BH 3.61 (≈4.0k); M_BH q16/q50/q84 (GP-marginalised) = 3.7k / 6.8k / 59k. Still SURROGATE-LIMITED (ESS ≈ 1 per draw; 78% of mass far from models) and the minimum is extrapolated below the best evaluated model — not quotable; needs models around (M_BH 2–6k, best geometries, wider sBH prior) and the M_BH prior floor lowered.

## v3_cells KL and Option-B cells (2026-12-17 ~07:10 UTC)
- **KL (M_rad prior), λ = 10, plain ADMM: hit the 20,000-iteration cap (4,313 s) — not converged.** Support 7,407 orbits (ridge: 12,968). KL penalty 154 (below the ~250 noise level, so λ=10 passes the penalty rule).
- KL + direct finish: certificate failed (gap ∞) at 4,000 iterations; weights differ from the plain run by 3.7e-5, Δchi2 +4.3.
- => In the production setup the quadratic-KL regulariser makes ADMM much WORSE conditioned (463 → >20,000 iterations), opposite to the hope. Needs solver work (diagonal preconditioning/ρ scaling for the 1/p weighting, or a different prior floor) before it can be adopted.
- Option-B α=0 byte check: parameters_pot.in identical to base with and without the seg component at α=0 ("v3_noseg == base: True", "v3_seg0 == base: True"); the AttributeError only truncated later input files (script fixed, full rerun queued in v3kl_cells).
- KL stall diagnosis (feature/production-v3-kl 0de7c1c): the KL shifts are tiny (mean 3.4e-5 vs the ridge's 0.03 on the unit diagonal), so the problem is nearly unregularised; ADMM support stays far from optimal. Fix: the direct finish is now a primal-dual active-set loop with the same certificate; on synthetics every case certifies (gap 0, support identical to Lawson–Hanson). Real-library rerun v3kl_cells launched on node 12.

## v3kl_cells (feature/production-v3-kl, B1 library, 2026-12-17)
| cell | ADMM it | finish | wall s | chi2 | kinchi2 | KL penalty | support |
|---|---|---|---|---|---|---|---|
| KL λ=10, default ρ | 1,510 | certified (gap 0, 3 attempts) | 1,709 | 639,587.83 | 603,043.38 | 154.45 | 6,810 |
| KL λ=10, ρ=0.3 | 860 | certified (gap 0, 1 attempt) | 1,445 | 639,587.83 | 603,043.38 | 154.45 | 6,810 |
| (ref) production ridge 0.03 | 463 | — | — | 651,955.43 | 610,356.93 | — | 12,968 |
- The two KL cells agree to 1e-10 and beat the unconverged plain run (639,743.68): **the KL fix works on real data**; ρ=0.3 is the faster setting.
- Note: the production ridge costs ~7.3k in kinchi2 relative to KL at λ=10 on this library (610,357 vs 603,043) — the ridge is the stronger, less principled constraint.
- Ridge regression cell: v3kl (new finish) identical to v3_r1_polish (170 it, max|Δw| 0, same 12,968 support) — the new finish does not change production ridge solves.
- Full Option-B input-file check crashed again in the test script (AttributeError 'LegacyOrbitLibrary' has no attribute 'LegacyWeightSolver'); the potential file (the only file the seg component touches) was already verified identical at α=0. Low priority script fix.
