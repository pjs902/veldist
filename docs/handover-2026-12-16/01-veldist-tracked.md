# 01 veldist tracked changes, TASKS.md, docs (audit)

Baseline `e9bba83` (2026-12-02). HEAD is still `e9bba83`; nothing committed. Audited read-only on 2026-12-16. Numbers below were re-derived by me unless marked UNVERIFIED. docs/fast-star-term.md is unpublished RV data: described structurally only.

## 1. Summary

- **src/veldist and tests are unchanged.** `git diff e9bba83 -- src tests` is empty, `git status` there is clean (11 modules in src/veldist, 48 tracked files under src+tests). Every "result" below is in experiments/, docs/ or TASKS.md. CLAUDE.md's new module list (veldist2d, dynamite2d, fitstat, binning, baseline, calibration*) matches files that exist.
- **TASKS.md grew +532/-1 lines (91 KB of diff) and is now unusable as a task list.** New material is stacked at the top, above "Acceptance criterion". Large parts are not veldist tasks at all: Gaia DR4 membership/XP/1P-2P/multi-cluster pipeline (mp_pipeline), NGC 1916 Roman CMD, presentation slides, DYNAMITE-turbo engineering. It needs splitting into veldist-paper tasks vs side projects.
- **Authorship of the TASKS.md additions is mixed, not all "unsupervised Gemini".** Entries dated 12-02 to 12-09 cite "user approved", "user decision", "user: resume all", "agy review", so a user-supervised session wrote them. Entries dated 12-11 to 12-13 (turbo, pocoMC, GP inference) carry no user reference. I cannot attribute by file content alone.
- **The paper-1 route changed three times in the file and the final state conforms to the standing decision.** 12-08: "A' = exact per-star likelihood" (conflicts); 12-08 later: "equalities dropped, paper 1 = veldist, exact solver = paper 2"; 12-09: "M/L library reuse PARKED; paper 1 = standard veldist histograms + DYNAMITE chi2". Consistent with memory. But the 12-08 A'/Laplace/h^p material (about 400 lines of TASKS.md and ~226 lines of docs/ml-reuse-investigation.md) is explicitly paper-2 and should be moved out of the paper-1 task list.
- **Dead code for a dropped approach was added to the tracked solver.** `direct_exact.py` gained `barrier_eq`, `solve_eq`, `Problem(eq_tag=)`, CLI `--eq` (about 200 of the 310 added lines) for exact intrinsic equalities, which the user dropped on 2026-12-08 and which the LP showed infeasible (min L1 violation 0.34%). Conflicts with "intrinsic rows stay penalties"; SIMPLIFY (delete).
- **The Laplace statistic is documented as biased for M/L and IMBH.** docs/ml-reuse-investigation.md and TASKS.md report production Laplace gives Upsilon_min 2.803 vs exact 2.919 (-0.116; 2.738 vs 2.858 on a second library) and biases the IMBH Delta by about -780 (unsharpened) / -790 (sharpened). I recomputed the arithmetic (consistent). This is an important caveat for any paper claim that uses the Laplace route, and it is internally consistent with "Laplace parked for paper 2". It does NOT touch the diag-chi2 route of paper 1.
- **The "turbo" speed-up claims check out against the data file I could read locally.** From experiments/fitstat/speed/validation_data/run12_v3_summary.json: 12/12 all_done, wall 144.48 min, 184,910 retries, 0 failed, mean d_kin -112.4 (sample sd 638.1; the quoted 610.9 is the population sd), range -1063.9..+1032.7, max |dw_box| 0.0034, shell L1 0.0024-0.0055. Caveat the file itself contains: d_kin scatter (about 600-1000) is comparable to the realisation jitter and to basin-scale differences the user cares about; rank agreement of 12 models spread over about 4e4 in kinchi2 is weak evidence of equivalence. It changes the orbit-integration physics (C2 spline potential, analytic BH, dither_rtol inheritance): different library from production gprun/prod. DECISION for the user before any paper-1 number uses it.
- **hst-covariance-audit.md and addback-uncertainty.md are internally consistent but propose extra machinery.** Numbers copy exactly; addback_unc.py exists and matches the doc's scenario definitions (I did not run it). The Woodbury rank-5 downdate in DYNAMITE is a new method; the doc's own recommendation for the IMBH question is "ignore". Simplicity says report S0-S4 as an envelope and stop.
- **Small tracked script edits are benign.** grid_test.py (adds gaia_dr4 set, loosens an assert to `in (K0, 27)`), ml_stretch_compare.py (ML0 env var, label only), ml_stretch_exact.py (allows /noise/ dirs, XW cross-weight mode skips an assert), r10_aniso.py/d2_maps.py/r_fits.py (origin-centred bin has no radial direction: +x fallback; legend/label env overrides; figsize x1.5), quality_sample.py (comment 5.43 -> 5.494 kpc). One real hazard: r10_aniso.py hard-sets figsize 1.5x and uses env overrides, which conflicts with "never set styles/dpi; global matplotlibrc" only marginally (figsize, not rc), but the fix `np.where(R>0, ..., [1,0])` in d2_maps.py silently assigns a fake direction to a bin at the origin; see verdict.
- **Doc errors found:** (i) A-prime table in docs/ml-reuse-investigation.md lists pack `s1` as s = 0.5807 / Upsilon 0.987, impossible for the identity point (s = 1, Upsilon 2.926): typo or stale row. (ii) addback-uncertainty.md uses N = 605,648 HST stars; row-accuracy-diagnostics.md uses 610,327 (+495 excluded) = 610,822: 0.85% difference, not reconciled (different packs?). (iii) docs/row-accuracy-diagnostics.md is titled 2026-12-07 but contains M7-M10 dated 12-08/12-09, and M7 states "decision: treat them as equalities" which M9 reverses (chronological, but the heading is misleading).

## 2. Inventory

| item | path(s) | what it is / does | date | evidence / status |
|---|---|---|---|---|
| src and tests | src/veldist/*, tests/* | no change | - | VERIFIED: `git diff e9bba83 -- src tests` empty; HEAD = e9bba83 |
| CLAUDE.md | CLAUDE.md (+8/-7) | drops "work not complete until git push" for "commit only publishable work, do not auto-push, never commit unpublished RV data (docs/fast-star-term.md)"; slow tests to run on an astronode not the laptop; module list expanded (veldist2d, dynamite2d, fitstat, binning, baseline, calibration*) | undated | VERIFIED by diff; edits agree with standing rules (no local compute). Author unknown. |
| TASKS.md | TASKS.md (+532/-1) | see section 2a | 12-02..12-13 | read in full via diff |
| ML reuse doc | docs/ml-reuse-investigation.md (+226) | follow-ups 12-05..12-09: LVM hist pin bug, gold-vs-stretch decomposition, roundoff/chaos tests, replica noise, A-prime ray plan, Laplace slope bias and h^p power-transform fix, sharpened rows | 12-05..12-09 | arithmetic re-derived (below); data on node UNVERIFIED |
| exact solver | experiments/fitstat/direct_exact.py (+310) | stretch (--quad/--quad-tag, per-set jacobian, F_cmp), fallback list for sharpened rows, repair(), barrier_newton fixes (feasible-start cap 0.999, warm-start lift, NOT CERTIFIED flag), barrier_eq/solve_eq/--eq (dropped approach) | 12-02..12-08 | VERIFIED by diff; not run |
| grid test | experiments/fitstat/grid_test.py (+3/-2) | adds `gaia_dr4` set (K = 17/25/27/33, half-width 111.45/2); assert loosened to K0 or 27 | 12-03 | VERIFIED by diff |
| stretch scripts | experiments/fitstat/ml_stretch_compare.py, ml_stretch_exact.py | ML0 env var for the label; /noise/ dirs allowed; XW=1 cross-weight mode skips the solved==laplace assert | 12-07/12-08 | VERIFIED by diff |
| fast-star script | experiments/fitstat/faststar/quality_sample.py (1 line) | comment 62 km/s at 5.43 kpc -> 62.8 at 5.494 | 12-03 | VERIFIED |
| figure scripts | experiments/fitstat/paper_figs/{d2_maps,r10_aniso,r_fits}.py | origin-bin guards; r10: R10_LABEL / R10_LEGLOC env, skips duplicate v4 curve, figsize x1.5; r_fits: `m["R"]>0` mask | 12-04..12-09 | VERIFIED by diff; figures not regenerated by me |
| addback doc | docs/addback-uncertainty.md (untracked, 51 lines) | refit of HST rotation-curve polynomial pcov; five covariance scenarios S0-S4; per-aperture sigma(v_add); likelihood cost | 12-08 | script work/addback_unc.py and .png exist (12-08 05:09), not run by me |
| HST cov audit | docs/hst-covariance-audit.md (untracked, 46 lines) | restates addback doc; proposes rank-5 Woodbury Schur downdate in DYNAMITE gram | 12-13 | design only, no code evidence |
| row-accuracy doc | docs/row-accuracy-diagnostics.md (untracked, 137 lines) | M1-M10 measurements of star-row bias, solver stiffness, equality feasibility, fine-library certification | 12-07..12-09 | numbers UNVERIFIED (node data); LP certificate and the dropped decision agree with memory |
| fast-star doc | docs/fast-star-term.md (+60/-1) | unpublished. Structure of change: a new bullet block on the NIRSpec RV sample inserted into the design section (use the whole sample, factorise the joint likelihood into a PM-selected term (a) and an RV-conditional term (b), checks, error floor, a table of RV values), a modified "flag star E" bullet, a to-do for the 102-star table, and a new section "9. Implementation status (2026-11-24)" with code pointers, mock-recovery and misspecification result tables and a gate statement | partly 11-24 (pre-Gemini), edits 12-0x | not quoted; do not commit |
| handover dir | docs/handover-2026-12-16/ | 00-index.md exists (written by the harness) | 12-16 | - |

### 2a. TASKS.md additions, extracted (task / result / decision, dated)

Placed at file top, before "Acceptance criterion":

1. **12-13 dynamite-turbo v3 and forensic audit** ($W/dynamite-turbo, branch feature/turbo-round, HEADs 5c684c2 -> 8d35eb6 -> e7596e8). Results: potential grid v3 (C2 tricubic B-spline + analytic BH/DM; claimed 565x/896x lower max force error), 16 MB streaming GPFS I/O (NNLS 74.5 -> 8.92 min solo), 12-model clean round 144.48 min (5.69x over dr4grid R2, 15.3x over R1), 184,910 vs 7,008,937 retries (37.9x), kinchi2 Spearman 1.0, d_kin mean -112.4. "DR4 finding": 1,920 intrinsic-mass cells with eim<1e-12 carry about 37k of 40k ridge-penalty chi2 and about 4.5% of mass sits on orbits whose col_j^2 jumps >10x across sampling phases (Delta chi2 +2890/-3315/-1229 between bit-identical or replica runs). Deliverables: hst-covariance-audit.md, vectorised pocoMC in $W/pocomc_pkgs, 32/32 unit tests.
2. **12-13 4-phase active-GP + surrogate pocoMC inference** (experiments/fitstat/inference/, $W/dr4std/inference/). Decision recorded: "direct pocoMC ruled out" (2,484 to 16,830 valid models, 20.7 d to 140 d at 64c). GP warp log1p(dchi2/2000) cut LOO error 3.05x on 41 models. Synthetic 7D recovery |bias| <= 0.10 sigma, width ratio 1.01-1.07, logZ -5.91 vs -5.89, IS ESS 21.1/24.
3. **12-08..12-11 fitstat row accuracy / solver diagnosis** (docs/row-accuracy-diagnostics.md): flat rows h^2-biased, sharpened rows 20-40x better but need an h/2 library (about 18 h Fortran re-run, "AWAITING USER OK"); stiffness = 16,000 intrinsic rows; equalities tried and found infeasible (LP certificate); barrier centring test not scale-free so earlier n*mu certificates in barrier_newton were not valid (fixed only in barrier_eq in the 12-08 note; the diff shows the same `lam2/(2 mu)` fix only in barrier_eq, while barrier_newton keeps `lam2/2 < cen_tol`: still invalid for its own certificate; it now just prints NOT CERTIFIED when the converged flag fails).
4. **12-08 route A'** (exact per-star rows via re-expansion at ridge 0): Delta F(008-005) 13697.1 vs direct 13691.6; ADMM QP does not converge at ridge 0. 6-point stretch ray: Laplace Upsilon_min 2.810 vs exact 2.894 (2.906 with LVM); power-transform quadratic in h^p (p = 0.44 HST / 0.60 Gaia / 0.45 MUSE) recovers 2.920 vs exact 2.919; transfers to library 008 (2.855 vs 2.858). IMBH pair: exact +7.5, Laplace -773, h^p -34.5 (unsharpened); sharpened +490 / -301 / +326, p = 0.40 gives +457. **Decision 12-09 (user): all of this is paper-2.**
5. **12-09 paper-candidate grid readiness** (DR4 MGE, DR4 PM hist K=27 69 bins r>=300", DR4 RVS 24 bins, DYNAMITE diag chi2). Decisions still open: PM error scaling, PM grid K (27 vs 15-17), membership thresholds, RVS-MUSE offset, ml range, n_max_mods. Smoke A/B: kinchi2 558,517 / 560,841. Findings: DR4 MGE skipped the 2" sigma floor (floored variant installed in the grid pack); RVS -5.87 km/s MUSE offset = 6-9 blended stars, not a zero point (RVS-APOGEE -0.10).
6. **12-10 GRID LAUNCHED** (user "resume all"): node-11 dr4grid, config = stage3 minus laplace keys, ml 2.4-3.4, q 0.20-0.75, Sobol 24 then GP batches of 12, n_max_mods 98. 12-12: round 1 (18 Sobol models) done; switched to dynamite-pool PooledModelIterator for round 2 (mid-run scheduler change to a fork; "SHA-256 identical" claim). Best R1 kinchi2 571,084 (001_008).
7. **12-11/12-12 integration profiling and Fortran speed-up** ($W/dr4std/inv/fort_prof/src_v14_godmode): up to 35x on a single shell; full library 33.80 -> 4.04 CPU-h (8.37x); IMBH Delta kinchi2 (71k - 5.7k) R1 +39,273 vs new +40,217.85 (+2.4%). Note the 2.4% shift in the IMBH discriminator relative to legacy.
8. **12-08 decisions** (user): equalities dropped; paper 1 = veldist; exact solver = paper 2; paper 1 must solve M/L rescaling for the veldist route. Then **12-09 supersession** (see 4).
9. Side projects logged here: 12-08 omega Cen presentation (26 slides); XP 356 nm test (AUC 0.836 -> 0.846); NGC 1916 Roman CMD / DOLPHOT runs (node-12), run1 vs run2 comparison; addback uncertainty pointer.
10. **12-02/03 DR4 PM for the outer set** (new "Gaia DR4 proper motions" block under "Now"): D0 done (71 bins), D-const (AvdM10 + 5.494 kpc), membership v2.1/v3/v4, error scaling vs oMEGACat, kinematic cut sample matches oMEGACat VI Table 2 to +0.5%/+0.2% (the doc itself retracts an earlier circular 3% match), DR4 veldist 71/71 bins, inner 300" cut (stars r<300" dropped because 56% of 120-351" DR4 stars are in oMEGACat), 69 bins / 30,035 stars, K=27 recommended (plain-row sigma bias -0.170 km/s at K=27 vs sharpened +0.005). Open: D1-D9 checklist items, negative-entry fraction of sharpened rows (51.6% / 57.2%).
11. **12-02/03 mp_pipeline** (multi-cluster 1P/2P kinematics with XP): hierarchical d(sigT/sigR) claims retracted/flagged DO NOT QUOTE by agy review; kill-gate NO-GO beyond r_J. Out of scope for the veldist paper.
12. **12-02..12-07 solver items**: feasibility cap, warm start lift; intrinsic rows quadres2 diagnosis (chi2 36712 at 1e4 vs 50324 at 3.2e4 = +13.6k); matched-M/L pair tests; sharpened-row fallback list; exact_lane.sh; patch of DYNAMITE np.allclose lookup to rtol 1e-12 in the LOCAL fork only (node worktree unpatched). Richardson-Lucy toy: "RL as configured is the worst". Realistic-width toy: flat rows bias argmin M/L by about -0.8%, sharpened by 0.1%.
13. **Ruled-out / done marks**: perspective-rotation item marked DONE; 12-05..12-07 gold-test decomposition and replica results; "stretch accepted pending implementation (LVM pinned, cell-width correction)".

## 3. Claims audit

| claim | status | evidence |
|---|---|---|
| src/ and tests unchanged since e9bba83 | VERIFIED | empty diff; clean status |
| turbo: 12/12 done, 144.48 min wall, 184,910 retries, 0 failed orbits, kinchi2 rank agreement, d_kin mean -112.4 and range, d_mass mean -95.2, d_tot mean -207.6, max dw_box 0.0034, shell L1 0.0024-0.0055 | VERIFIED | recomputed from run12_v3_summary.json (12 models) |
| "sd 610.9" for d_kin | VERIFIED as population sd (sample sd 638.1) | same file |
| "zero systematic bias" | CONTRADICTED in strength | mean -112 +- 184 (standard error) is consistent with 0, but with N = 12 it cannot exclude a bias of order 300; individual d_kin up to |1064| |
| 5.69x / 15.3x over dr4grid R2 / R1 (13.7 h / 36.9 h) | UNVERIFIED | needs dr4grid logs; R1 36.9 h figure matches "about 37 h" elsewhere |
| force-error 565x / 896x better (3.01e-7 vs 1.70e-4 etc.) | UNVERIFIED | validation_data/force_err_{legacy,turbo}.txt exist but I did not parse them |
| dynamite-turbo HEADs 8d35eb6 / e7596e8, branch feature/turbo-round | VERIFIED | git log on node (HEAD e7596e8; 5c684c2, 8d35eb6 present) |
| 32/32 unit tests passed | UNVERIFIED | not run (read-only) |
| 12-13 inference run completed | VERIFIED | node log ends "Done. Outputs in .../dr4grid_posterior ... exit 0" (2026-12-15T16:57) |
| inference: bias <= 0.10 sigma, ESS 21.1/24 | UNVERIFIED | synthetic-truth outputs under figs/inference_validation not parsed here (see section 02) |
| "direct pocoMC ruled out" (140 d at 64c) | UNVERIFIED | arithmetic of model counts not checkable; reasoning plausible |
| cell-width bias: slope 5.7e3 per unit s, c 2.37e6, delta s 1.2e-3, 0.24%, 1.9 formal sigma | VERIFIED (arithmetic) | 5.7e3/(2*2.37e6) = 1.2e-3; 2*delta s = 0.24%; 1.2e-3 * sqrt(2.37e6) = 1.85 |
| replica scatter: rms 175, per-library 124, remainder 290 = 1.7 sigma | VERIFIED (arithmetic) | sqrt((100.6^2+227.2^2)/2) = 175.7; 175/sqrt2 = 124; 290/175 = 1.66. Based on two replica pairs only; the doc itself says uncertain by about 2x |
| Laplace vs exact Upsilon_min gap -0.116 / -0.120 (libs 005/008) | VERIFIED (arithmetic) | 2.919-2.803, 2.858-2.738. Quadratic fits to 6 points with exact-curve residuals up to 140-200 (p<=0 star switches) |
| s_min 0.9945 -> Upsilon 2.894, 0.9800 -> 2.810 | VERIFIED (arithmetic) | 2.92575 * s^2 |
| h^p with p fixed from library 005 transfers to 008 | UNVERIFIED (raw data on node) | doc reports residual -0.003; a single transfer, p chosen empirically (zero crossing), no derivation; doc itself lists "principled p" as open |
| Laplace biases IMBH Delta by about -780 | UNVERIFIED (raw data) | internally consistent across three tables (-773 / -301 / -221.7 etc.); depends on dropping 149 HST apertures with p<=0 stars in the sharpened case |
| LVM part of gold gap is a pipeline bug (hist width x 1/S) | VERIFIED by internal consistency (112.879 vs 108.907 = 1/0.9648 ratio 1.036), source files UNVERIFIED | ml_stretch_pack.py not in tracked diff |
| roundoff/chaos: 1e-9 nudge gives same per-orbit L1 as Upsilon rescaling | UNVERIFIED (node data) | table in doc; claim internally coherent |
| equalities infeasible: LP min L1 violation 0.34% of |d|_1 = 15.49; dual-certified | UNVERIFIED | 0.052470/15.49 = 0.339% arithmetic OK; certificate on node |
| barrier_newton "not valid certificates" | PARTLY VERIFIED | diff adds a `centred` flag and NOT CERTIFIED print but leaves the unscaled `lam2/2 < cen_tol` test in barrier_newton; only barrier_eq uses lam2/(2 mu). The "fixed only in barrier_eq" statement in TASKS is accurate; the older solver is still logically weak |
| addback doc: chi2 31.5, 27 dof, scale 1.168, coefficients | UNVERIFIED (not run) | script present with matching scenario definitions (S0 curve_fit default, S1 absolute_sigma, S2 indep 0.026, S3 common 0.026, S4 common 0.010); numbers copied verbatim into hst-covariance-audit |
| audit doc: "S2/S3/S4 = S1 + ..." | VERIFIED | addback_unc.py builds S2-S4 by GLS on np.diag(E**2) plus the systematic term (absolute errors, no chi2 rescale), i.e. an S1 base; addback-uncertainty.md labels them only "+0.026" without naming the base |
| audit doc: DYNAMITE has pm_shift_basis / RotationRows / _solve_relative_vp / construct_gram_and_rhs_blockwise | VERIFIED (pm_shift_matrix not checked) | /Users/pesmith/research/dynamite-fitstat (HEAD 35c86c3) dynamite/weight_solvers.py: _solve_relative_vp l.3134, construct_gram_and_rhs_blockwise l.2059, pm_recentre_mode l.3703, RotationRows l.1485/2105/3046, kinematics.pm_shift_basis l.2862/3027 |
| audit doc: "pcov is discarded; absolute_sigma False" | VERIFIED | notebook cell: `popt, pcov = curve_fit(fit_function5, X, Y, sigma=Yerr)` |
| "1404 x 529 = 7.4e5 cells" | VERIFIED (arithmetic) | 742,716 |
| IMBH addback cost <= 1.3 (<0.7% of 199) | VERIFIED (arithmetic) | 1.3/199 = 0.65%. But the "-199" itself is the unsharpened direct-exact value that the same TASKS.md later says is biased |
| DR4 first-model/stage numbers (kinchi2, gold per-set) | UNVERIFIED | node logs |
| A-prime table: pack s1 s = 0.5807, Upsilon 0.987 | CONTRADICTED | identity point must be s = 1, Upsilon = 2.926 (the 12-08 results text treats r0_s1 as the identity). Other rows check: 2.92575 * 0.9472^2 = 2.625, *0.9648^2 = 2.723, *1.0332^2 = 3.123 |
| TASKS 12-05 note says "(1.036 = 1/s)" gives +183 p<=0 stars | consistent with ml-reuse doc | same numbers repeated |
| 12-12: "exact production Fortran binary so 100% SHA-256 identical to R1" | UNVERIFIED | node logs; refers to switching an in-flight production grid to a forked scheduler |
| "Live production dr4grid untouched" (12-13) vs 12-12 "Switched cleanly to dynamite-pool" | CONTRADICTED in wording | production dr4grid R2 itself ran on the dynamite-pool fork (config_pooled.yaml, switch_to_pooled.sh exist on node). "Untouched" can only mean not switched to turbo v3 |
| dr4grid on node: statistic diag | PARTLY VERIFIED | config.yaml has ridge_lambda 0.03, n_max_mods 98, n_max_iter 10; no `statistic` key (diag default), no laplace keys |
| 12-02 DR4 kinematics match oMEGACat VI to +0.5% / +0.2% (non-circular) | UNVERIFIED | external files; the earlier circular 3% match is explicitly retracted in the same entry |

## 4. Conflicts with standing decisions and simplicity

- **Paper 1 = standard veldist + DYNAMITE chi2.** Final TASKS state conforms (12-09 decision, grid uses diag). Conflicts: (a) the A'/exact-per-star block, direct_exact.py stretch/fallback/repair code, docs/ml-reuse-investigation.md follow-ups, row-accuracy-diagnostics.md are all Laplace/exact/reuse = paper 2; they sit in the paper-1 task list. (b) **"Paper 1 must also solve the M/L rescaling (reuse_orblib_across_ml)"** (user 12-08) is retained in TASKS as an open requirement while the 12-09 entry parks library reuse; the two lines conflict in one file. Ask the user which stands.
- **Intrinsic rows stay penalties.** direct_exact.py still carries barrier_eq/solve_eq/--eq (eq_tag). Dead; remove.
- **DYNAMITE production = node gprun/prod.** (a) dr4grid uses a new config derived from gprun config_stage3 with DR4 MGE, floored sigma 2.0", RVS R>=6' only (18 of 24 bins), q range and ml range changed, plus dynamite-pool fork; it is a new production, not gprun/prod. (b) dynamite-turbo changes the integrated physics (C2 spline, analytic BH/DM, dither_rtol inheritance, qgrid_light_only). Anything labelled "production" after 12-12 is not the 11-xx production library.
- **HST statistic must be simple.** Laplace + h^p per-set power (0.44/0.60/0.45, calibrated per row type: 0.40 for sharpened) is the opposite of simple; so is a rank-5 Woodbury downdate. Both correctly parked.
- **No local compute.** TASKS entries show node jobs (good). TASKS 12-07 still lists "stretched packs come from the laptop (ml_stretch_export + c3_hst_terms)"; flagged as a design gap. The 12-02 laptop OOM entry is an incident, not a violation.
- **Method complexity (user's new top principle).** New pipeline stack is heavy: GP warp + Kriging-believer BAPE + surrogate pocoMC + joint-GP marginalisation + 24-model OOS verification; Fortran fork with 14 stacked variants; Woodbury nuisance marginalisation. None is required for "histograms + DYNAMITE chi2 + quoted grid". Needs the user's call whether a simpler grid + profile is enough.
- **Acceptance (v_mean/sigma, no h3/h4).** No conflict found; DR4 notes repeat "h3/h4 not a gate".
- **Process.** TASKS.md should list open work items; it now holds multi-hundred-line lab-notebook narrative, with timestamps, job names and node paths. CLAUDE.md says "Update TASKS.md directly when tasks are added or completed"; narrative should move to docs/.
- **Figures.** r10_aniso.py: figsize forced x1.5 and `R10_*` env overrides; memory says do not set styles/dpi (figsize scaling alone is mild). `fig.savefig(..., dpi=200)` for the png was already present (not new).

## 5. Verdict per item

| item | verdict | why |
|---|---|---|
| src/tests | KEEP | unchanged |
| CLAUDE.md edit | KEEP | matches no-auto-push, no-local-compute, no unpublished RV data; confirm with user it was theirs |
| TASKS.md additions | SIMPLIFY | split: (1) open veldist/paper-1 tasks, (2) paper-2 parked, (3) side projects (mp_pipeline, NGC 1916, XP) to their own repos; leave dated results in docs/ |
| docs/ml-reuse-investigation.md follow-ups | KEEP (paper-2 archive) | careful, self-consistent (arithmetic checked); fix the s1 = 0.5807 row |
| docs/row-accuracy-diagnostics.md | KEEP (paper-2 archive), retitle | dated heading wrong; contains the equality-infeasibility proof |
| docs/addback-uncertainty.md | KEEP | cheap quantification; reports an envelope; confirm popt/pcov saved with the curve |
| docs/hst-covariance-audit.md | SIMPLIFY | keep the S0-S4 table and "IMBH: ignore"; drop the DYNAMITE Woodbury blueprint unless a referee asks |
| docs/fast-star-term.md | KEEP, DO NOT COMMIT | unpublished RV data |
| direct_exact.py stretch/fallback/repair parts | NEEDS-TEST | paper 2; never run by me; solver stalled at F ~4e13 on sharpened problems (TASKS 12-07) |
| direct_exact.py barrier_eq/solve_eq/--eq | DROP | dropped decision, infeasible |
| barrier_newton centring test | SIMPLIFY | apply the scale-free decrement fix there too, or stop quoting its certificate |
| grid_test.py gaia_dr4 | KEEP | needed for K choice; the loosened assert (K0 or 27) is a hack, tidy |
| ml_stretch_compare/exact tweaks | KEEP | harmless |
| d2_maps/r_fits origin guards | SIMPLIFY | a bin centred on the origin should be excluded from radial/tangential panels, not assigned +x; r_fits does exclude it (R>0 mask), d2_maps assigns +x |
| r10_aniso env overrides | SIMPLIFY | pass labels as arguments; remove figsize scaling |
| quality_sample.py comment | KEEP | |
| turbo claims | NEEDS-TEST | equivalence via d_kin scatter vs jitter; require a replicate-of-legacy distribution (more than one rep) before any paper-1 number uses it |
| GP/pocoMC inference | NEEDS-TEST then likely SIMPLIFY | validated on synthetic only; not on production data |

## 6. Open questions for the user

1. Did you make the CLAUDE.md edits yourself (or approve them)? Authorship of TASKS.md entries 12-02..12-09 looks user-supervised; 12-11..12-13 do not.
2. Paper 1 and M/L: is "paper 1 must solve M/L rescaling for the veldist route" (12-08) superseded by "reuse parked" (12-09)? Both lines remain in TASKS.md.
3. Should direct_exact.py keep any of the exact-equality code? Recommended: delete.
4. Which library does paper 1 quote: legacy gprun/prod, dr4grid (pooled fork), or turbo v3? The turbo equivalence test has N = 12 and jitter comparable to d_kin.
5. Open grid decisions from 12-09: PM error scaling, PM K (27 vs 15-17), membership thresholds, RVS offset, ml range, n_max_mods; one dr4grid pack choice already baked into the running grid (18 of 24 RVS bins, floored MGE).
6. The +2.4% change in the IMBH discriminator between legacy and the new Fortran (12-12 table) is within jitter claims but is the headline quantity: acceptable?
7. Where should side projects (mp_pipeline XP kinematics, NGC 1916 Roman) be tracked, instead of veldist TASKS.md?
8. h/2 library re-run (about 18 h) was "AWAITING USER OK" on 12-08; moot if exact/sharpened rows are paper 2?

## Not checked

Did not run any script, test or fit. Did not open node raw data for the ml-reuse/roundoff/replica numbers (arithmetic only), did not diff `work/` (gitignored), did not parse force_err or other validation_data files beyond run12_v3_summary.json, did not verify the Gaia DR4 notebook results. pm_shift_matrix (named in the audit doc) was not looked up.
