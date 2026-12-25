# 02 - veldist untracked experiment code and results (experiments/fitstat/, .licenses/, uv.lock)

Auditor: read-only inventory, 2026-12-16. Scope: the 283 untracked files from `git status --porcelain --untracked-files=all` (list saved by me in scratch; counts below). Node checks done on astro-node-10 via ssh (ls/head/grep only). Nothing was run, no fits, no tests. All "VERIFIED" below means I read the number in a file on disk; I did not re-run any experiment. Fast-star numbers are not quoted anywhere here (fast_stars_goold26.ecsv is addressed in section 4).

## 1. Summary

- Gemini built a second, parallel research programme inside experiments/fitstat/ (turbo solver, GP+pocoMC posterior over the 7D grid, "Grid v2" with new ridge/mass-row/dataset-weight/M/L choices, kappa=N_corr composite-likelihood factors, Kamann M/L). None of it is in the paper-1 plan (histograms + DYNAMITE chi2, standard veldist). It is a large complexity increase; most of it should not enter paper 1 as is.
- Turbo v3 speed claims are the best-evidenced part. I re-derived from `speed/validation_data/run12_v3_summary.json`: 12 models, wall 8669 s = 144.5 min, mean d_kin -112.4 (population sd 610.9, range -1064..+1033), Spearman 1.000, 7.96 CPU-h/model, retries 37.9x fewer. These match TASKS.md lines 13-16. Caveat: d_kin of +-1000 is the same size as the realisation jitter Gemini itself reports (sigma 600-1300), so "equivalence" means "not distinguishable", not bit-identical. The turbo code itself lives on the node (dynamite-turbo, dynamite-v2), outside this repo; only the benchmarks are here.
- The posterior (active_gp_inference.py, dr4grid_final_N184) is a GP surrogate of kinchi2 + pocoMC at an ad hoc chi2 temperature T=2000 (log L = -0.5 dchi2/T), hard/soft escape-velocity terms from 12 fast stars, tidal truncation r_t=2800", several GP warps (log1p, linlog, linear_basin). Headline M_BH (N=184, hard escape, T=2000) is 24,200 (+18,800/-9,100) Msun (16/50/84 = 15,100/24,200/43,000). The kinematics-only run in the same summary gives a lower median (16,400, 6,600-36,500). This is not simple, and the posterior width is set by the chosen T, not by a calibrated likelihood. Also the "audited" summary says GP noise is inferred (sigma_1k 250-380) while Phase-4 OOS z-sd is 0.50-0.72 (GP over-dispersed), so the stated widths are conservative but not calibrated.
- Grid v2 (stage_grid_v2.py, run_grid_v2_benchmark.py, test_v2_*.py, ab_gram_study.py, ab_scorecard.py, build_option_b_mge.py): replaces the production solver settings with uniform-w ridge mu=1e5, 40 shell mass-conservation rows replacing 16,000 intrinsic rows, ADMM rho-tuning, hand-chosen Pareto dataset weights (veldist 8, hst_pm 1, lvm 8, gaia_pm 4, rvs 8), and a new "Option-B" multi-mass LIMEPY M/L(r) component with a free alpha_seg. These contradict the standing decisions "intrinsic rows stay penalties" (they are changed into shell sums plus a floor) and "HST statistic must be simple" (dataset weights, kappa-smoothed weights). Grid v2 was staged on the node but NOT launched (grid_v2/NGC5139_output has no all_models.ecsv; run_dr4grid_v2.sh not started).
- The v2 benchmark audit shows the new solver does not converge: benchmark_v2_audit.json has admm_success=false, admm_iterations=6000 (cap), elapsed 3874 s for bench_00, and hst_ap9_sb_ratio=0.151, hst_max_abs_sb_err=0.93 (HST aperture surface brightness fit to 15% of observed in one aperture). nnz_orbits 2812. Treat v2 "proofs" as unproven.
- ab_gram_study.py (864 lines) = 22-variant factorial A/B of weighting (P1), regularisation (P2), mass (P3) via cached Gram matrices; ab_scorecard.py = 5-pillar scorer (exact per-star -2lnL, diag chi2, PA-corrected Gaia sigma_R/T, 3D shell errors, N_eff). Both import node-only code (dynamite-v2, libfast_orblib.so) and hard-code node paths; ~60 GB RSS per model, node-11 only. No result file recording the A/B outcome exists locally (only stage0_baseline.json and ncorr_godambe.json on node ab_proto/, wave1/ empty). So the study's conclusion is UNVERIFIED/absent.
- measure_ncorr.py computes kappa = (1/p) tr(I_exact^-1 I_diag), per aperture. Measured medians (ncorr_summary.json): HST mu 21.6 / sigma 41.2; Gaia PM mu 9.2 / sigma 19.8; MUSE mu 4.6 / sigma 7.9; RVS (multinomial only) 4.1 / 4.8; LVM 1 by construction. This is the same calibration-kappa idea TASKS.md already assigns to paper 2 (line 432). Dividing chi2 by kappa changes the paper-1 statistic by a factor of 4-40 between datasets: a major conflict with the "simple statistic" rule. The theory (Godambe/Satterthwaite trace formula used as a chi2 divisor, with I_diag treated as the sensitivity matrix, no sandwich) is NOT validated here.
- Kamann M/L (kamann_ml/, kamann_proto_results.json): 3 logistic M/L(r) models at the 007_001 geometry. kam01_mild gives kinchi2 567,880 = +13,217 vs 007_001 (554,663). Worse, i.e. constant M/L preferred over these three. Only 3 points, 1 geometry, no M/L gradient fit. Not a result.
- Housekeeping risks: (a) three plot scripts set rcParams / dpi (plot_inference_diagnostics.py, plot_turbo_validation.py, plot_2d_kinematic_maps.py) against the "global matplotlibrc, never set rcParams" rule; (b) top-level helpers (diag_solve_one.py, dump_model_lvm.py, exact_lane.sh, stretch_*, hp_rescore.py, ml_stretch_stardiff.py, noise_finish.py, fine_pack.py) are paper-2 / exact-solver tooling (docs/ml-reuse-investigation.md) from 12-03..12-09; (c) `uv.lock` (mtime Nov 17, predates the Gemini period) and `.licenses/` (an arXiv API notice from a literature search, 2026-12-14) are untracked and should be decided on, not auto-committed; (d) active_gp_inference_v2.py exists on node but NOT in the repo (grid_v2 launcher references it), as do dynamite-v2 and dynamite-turbo commits e704537..e7596e8 (not pushed anywhere I checked).

## 2. Inventory

Dates are laptop mtimes (Gemini period 2026-12-02..16 unless stated). "node" = $W = /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat.

### 2.1 Top-level fitstat scripts (paper-2 / exact-solver lineage, 12-03..12-10)

| item | path | what it does | date | status |
|---|---|---|---|---|
| diag_solve_one.py | experiments/fitstat/diag_solve_one.py | Re-solve one model with 'diag' statistic in a private copy (NNLS.solve); asserts path contains /veldist-fitstat/dr4std/ | 12-09 | One-off, node paths hard-coded (sys.path to /nexus/.../pesmith, grid_env). Reads fine; guard prevents writing outside private copies. |
| dump_model_lvm.py | .../dump_model_lvm.py | Model LOSVD moments per LVM aperture at given weights (Sheppard-corrected, GH first order) | 12-08 | Reusable-ish diagnostic; node-only |
| exact_lane.sh | .../exact_lane.sh | Exact-likelihood grid lane with Upsilon reuse, barrier solve warm-start chain | 12-07 | Paper-2 (exact solver, M/L reuse). Own comment: results only in per-(library,stretch) npz, not written to all_models. 14 GB cache cleanup |
| export_stars_gaia_dr4.py | .../export_stars_gaia_dr4.py | Re-runs gaia_dr4_veldist.ipynb cells 0..40 to export per-star (Laplace) rows, K=27, plain/sharpened, xwest->xeast | 12-03 | Paper-2 data prep; depends on omegaCen/dynamite_dataprep (cwd). Frame handled via dynamite_frame.convert_datapack (consistent with CLAUDE.md frame warning) |
| fine_pack.py | .../fine_pack.py | Fine-velocity-grid HST pack for h/2 test library | 12-08 | Paper-2 row-accuracy certification |
| grid_run.py | .../grid_run.py | Paper-1 candidate grid driver: BayesOpt (24 Sobol, batches of 12, qLogNEI + trust region + escape feasibility) under standard 'diag' chi2; fork of gp_run.py | 12-10 | Most paper-1-relevant top-level script. Run with cd $W/dr4std/grid, MKL 16 threads, PYTHONPATH=$W/dynamite-6aa90a7. Reusable. Note uses torch with thread/affinity workarounds |
| mkpack_grid.py | .../mkpack_grid.py | Builds dr4std/grid/input/NGC5139_dr4grid_xeast from smokeB copy + mge_dr4_floor2; drops RVS bins with R<360" (new ids) | 12-10 | One-off, asserts dst absent. Hard-coded node G. Also copied to node dr4std/mkpack_grid.py |
| hp_rescore.py | .../hp_rescore.py | Scores a model with Laplace quadratic in h^p (p defaults hst 0.44, gaia 0.60, veldist 0.45) | 12-09 | Paper-2, fitted exponents "calibrated on library 005 vs exact, checked on 008" - UNVERIFIED, not simple |
| ml_stretch_stardiff.py | .../ml_stretch_stardiff.py | Per-aperture/per-star decomposition of 2026-11-25 data-stretch failure | 12-05 | Paper-2 forensic, one-off |
| noise_finish.py | .../noise_finish.py | Finish noise-replica library whose intrinsic-mass step failed (symlink hack) | 12-06 | One-off repair; asserts path under /veldist-fitstat/noise/ |
| stretch_r0_setup.sh | .../stretch_r0_setup.sh | Sets up private all-unsharpened ridge-0 4-pass stretch solve | 12-08 | Paper-2 one-off; idempotent-refusing |
| stretch_us_pack.py | .../stretch_us_pack.py | Unsharpened stretched pack from sharpened stretch pack | 12-08 | Paper-2 one-off |
| grid_config_dr4std.yaml, grid_config_dr4std_pooled.yaml | .../grid_config_*.yaml | 16 KB / 15 KB DYNAMITE configs for the dr4std grid (pooled variant) | 12-10/12-11 | Not read in detail. Need diff vs prod config (gprun/prod is the standing production config). NEEDS-TEST |
| paper_figs/r13_model_profiles.py | experiments/fitstat/paper_figs/ | Model vs data radial profiles per dataset at one orbit-weight tag (imports d2_maps, d3_profiles) | 12-03 | Paper figure candidate; needs tracked d2_maps (modified, other section) |

### 2.2 inference/ (DR4 grid GP posterior, audits, Grid v2)

| item | path | what | date | status |
|---|---|---|---|---|
| active_gp_inference.py | inference/ (2023 lines) | 4-phase pipeline: basin discovery (Sobol/qLogNEI), BAPE active learning on log1p-warped GP, surrogate pocoMC with 128-draw GP epistemic marginalisation, 24-model OOS verification | 12-16 (touched) | Used for N=64 and N=184 results. Largest, most complex file; deployed copy on node plus a v2 variant not in repo |
| run_dr4grid_inference.sh | inference/ | Launcher (dry-run / --live; refuses live write without guard), pocomc_pkgs on PYTHONPATH, MKL/OMP 8 | 12-14 | Reusable, node-only |
| run_final_audited_posteriors.py | inference/ | "5-auditor" final suite: audited GP (linear GP guarded by log1p(15k) GP, noise floor 250), strict OOS on which_iter>=15 models, soft Bayesian P_bound from 12-star catalogue rescaled to D=5.494 (5.494/5.43), tidal truncation r_t=2800", tempering T in {600,1000,1263,2000,4000}, pocoMC n_tot=4096 | 12-15 | Produces dr4grid_final_N184/audited_linlog/*.npz (8 scenarios) |
| plot_* (8 scripts) | inference/plot_*.py | Posterior corners, enclosed mass, Goold26 synthesis, 2D kinematic maps, audited N184, counterfactual chaos/slices, option-B M/L, v2 causal proof | 12-14..16 | One-off figure scripts with hard-coded /Users/pesmith paths. 3 of them set rcParams (see section 4) |
| audit_iter6_turbo_models.py, audit_iter6_deep_observables.py, audit_d5250_saved.py | inference/ | Read-only audit of dr4grid iter 6 (turbo v3) vs Legacy iter 0..5: config diff, per-dataset chi2, ring moments | 12-15/16 | One-off; stage decompressed copies under $W/turbo-v4-proto/audit_tmp |
| audit_iter6/*.json | inference/audit_iter6/ (4 json, 1.2 MB part2_deep_audit) | Results of the audit scripts | 12-14 | Result; headline not extracted |
| diff_cf01_vs_701.py/.json, counterfactual_summary.json, run_counterfactual_batch.py | inference/ | Counterfactual batch around best model 007_001: M_BH in {100, 3162, 5500, 30000}, fM in {2.5,3.0}, D=5.25 kpc | 12-14/15 | Results: below |
| gaia_anisotropy_feasibility.py, gaia_aniso_results.json, plot_gaia_anisotropy_diagnosis.py | inference/ | Outer Gaia sigma_T/sigma_R feasibility: reweight Gaia x10, x50, gaia-only | 12-15 | Dataset-reweighting study. Argues outer tangential anisotropy cannot be fit; "sigma_R hard virial wall" claim UNVERIFIED |
| eval_d5250_cf07.py, d5250_cf07_audit.json | inference/, grid_v2_figs | D=5.25 kpc, ml=2.78 counterfactual re-solved with v2 vs v1 settings | 12-16 | cf07 v2: all_models kinchi2 706,457 (Pareto-weighted), unweighted 541,796; ADMM not converged (6000 it) |
| build_option_b_mge.py, plot_option_b_ml.py, test_v2_option_b_ml.py | inference/ | Option-B multi-mass LIMEPY spherical excess MGE (delta=0.17; alpha_seg in [0,2]); unit tests for MassSegregationMGE | 12-16 | New physics component in dynamite-v2 (not in this repo) |
| stage_grid_v2.py | inference/ | Stages $W/dr4std/grid_v2 (8D config: m-bh, mscale-sbh, rscale-sbh>=0.85, q,p,u, ml, alpha-seg), links inputs, writes run_dr4grid_v2.sh. Does not launch | 12-16 | One-off; staged only |
| run_grid_v2_benchmark.py, benchmark_v2_audit.json | inference/, grid_v2_figs | 3-model benchmark (m100 const, m20k const, m20k Option-B) with Fix 1A/1B/1C/3b | 12-16 | Not converged; see claims |
| test_v2_eim_and_weights.py, test_v2_fix1ab_proof.py, v2_fix1ab_proof(.json,_partial) | inference/, grid_v2_figs | NNLS-only tests on existing libraries (cf01, 007_001, cf04) under baseline / eim floor / uniform-w ridge / 40-shell rows / Pareto weights | 12-15/16 | Name "test_" but are analysis scripts (not pytest, hit node paths); would be collected by pytest if run from repo - fix before any CI. Results: stage |
| run_p4_ab.py | inference/ | Stage/integrate orbit-grid A/B variants P4a (36x22x19) and P4b (30x25x20) | 12-16 | Node ab_proto/p4_a exists; no result locally |
| ab_gram_study.py | inference/ | see 2.4 | 12-16 | |
| ab_scorecard.py | inference/ | see 2.4 | 12-16 | |
| measure_ncorr.py | inference/ | see 2.4 | 12-16 | |
| dr4grid_posterior_N64/ (+vesc_on/off_T2000) | inference/ | First GP posterior (N=64): convergence, LOO, surrogate posterior npz | 12-14 | Superseded by N184 |
| goold26_posterior_N69/{kin_only,goold26_nw,goold26_avdm10} | inference/ | 3-way posterior: no V_esc, V_esc with NW offset centre [-0.372,+0.408]", V_esc with AvdM10 centre | 12-14 | Uses fast_stars_goold26.ecsv |
| dr4grid_final_N184/ | inference/ | all_models.ecsv (184 models), inference_summary, LOO, convergence, verification (24 OOS), best_012_002_fitstats, audited_linlog/ (8 scenario npz + summaries) | 12-15 | Final N=184 posterior |
| fast_stars_goold26.ecsv | inference/ | 12 fast stars: A-E,H-L from Goold+26 Table 1 plus oMEGACat II PMs, F-G from Haeberle+24; vlos = RV-232.99 | 12-14 | Header says published sources only. See section 6 (arXiv id check) |
| dynamite_analysis_plots_N64/ | inference/ | 42 plot files | 12-14 | Figures only |
| grid_v2_figs/ | inference/ | 21 files: mge.ecsv, mge_seg_limepy_d017.ecsv, option_b_mge_fit.json (258 KB), ncorr_godambe.json 80 KB, ncorr_summary.json, kamann_proto_results.json, stage0_baseline.json, v2_fix1ab_proof(+partial), benchmark_v2_audit.json, d5250_cf07_audit.json, 5 PDFs, plots_m20k/ (38 files) | 12-16 | Results and figures of v2 work |

### 2.3 turbo_v4/ and speed/ and figs/

| item | path | what | status |
|---|---|---|---|
| turbo_v4 roadmap | turbo_v4/TIER1_TIER3_V4_ROADMAP.md | plan | not read in detail |
| Tier-1A | bench_tier1a_nnls.py, bench_tier1a_zerocopy.py, v4_patches/pack_strided_pm_tiled.c | OpenMP threads set to 16 after fork (libgomp stuck at 1 under env.sh), remove A_g.shape[0]>=512 sparse cliff, zero-copy strided PM pack | results/tier1a_results.json: both sp=4000 and 6500 give identical chi2 653044.2337 / kin 611389.672 (bit-level agreement across settings); gram 895 s vs 1000 s. No baseline row in the json, so "speedup" UNVERIFIED |
| Tier-1B | bench_tier1b_integrators.py, ..._v2.py, ..._e2e_dprkn8.py, .f90 x4, v4_patches/dprkn_integrators.f90 | DPRKN8 8(6) FSAL replaces DOP853 for orbit integration | e2e_dprkn8_summary.json: integration wall 197.1 s -> 95.9 s (1.58x sum-wall, 1.86x boxes, 1.24x tubes), nfcn ratio 2.60, but chi2_tot differs by +7,079 and kinchi2 by +265 on the same orbits. Not bit-exact; changes the physics integrator |
| Tier-3A | bench_tier3a_multifidelity.py, multifidelity_gp.py | AR(1) co-kriging (dithering 1 as LF, 3 as HF) | tier3a_real_dith1_results.json: LF vs HF Pearson r 0.984, Spearman 0.943, slope 0.99, but raw diff mean -44,299 +- 14,100 and linear residual RMS 14,083 on 6 models. LF bias 44k >> jitter 1k, residual 14k >> 600-1300; 6 points; ran 6596 s on 16 cores (18.3 min/model). Not usable as a drop-in; DROP |
| Tier-3B | bench_tier3b_eim_floor.py, results/tier3b_eim_summary.json | Intrinsic-mass (eim) floor ablation | Relates to the "intrinsic rows" decision. Not read in detail |
| speed/dynamite_pocomc.py | speed/ | Vectorized pocoMC wrapper with surrogate / direct modes | Direct mode "ruled out" (2,484-16,830 models); surrogate mode feeds active_gp |
| speed/plot_turbo_validation.py + validation_data/ (14 files) | speed/ | 6-figure validation suite; data: force_err_*.txt, nnls_bench.json, run12_v3_summary.json, round12_timeline.json, scaling_model.json (8.0 CPU-h/model; 4.5 integration + 3.5 NNLS; efficiency 0.88), profiles | Sets rcParams (violates global-rc rule). run12 numbers VERIFIED |
| figs/turbo_validation/ | 6 PDFs + index.html | fig1 force accuracy ... fig6 pocoMC scaling | Figures; not visually inspected by me |
| figs/inference_validation/{synth_val,dr4grid_n52,dr4grid_dryrun} | 7 files | synthetic-truth validation of active-GP | not inspected |

### 2.4 The three files you asked about

**ab_gram_study.py** (inference/, 864 lines, 12-16). In-memory component-Gram factorial A/B for P1 (Weighting), P2 (Regularization), P3 (Mass): builds raw float64 Gram matrices once per model using dynamite-v2 NormalEquationAccumulator + _feed_kin_chunks, then solves 22 isolated/interaction variants with AdmmNonNegSolver, scoring all with ab_scorecard in one pass. Variants include per-aperture kappa(R) weights (P1b, P1c with floor_fraction 0.05, smoothed in 8 knots), Eddington shell priors (compute_eddington_shell_prior), shell prior weights, intra-shell Laplacian (add_intrashell_laplacian). Node: astro-node-11 only (1,290 GB RAM, ~60 GB peak RSS/model); inserts dynamite-v2 and dr4std/ab_proto on sys.path. Never-touch list: dynamite-turbo, grid, grid_v2. One-off study harness (not reusable outside this campaign). Obvious issues: (i) imports kappa from ncorr_godambe.json produced by measure_ncorr.py, so the A/B inherits the unvalidated kappa; (ii) extremely hard-coded ("LVM_SHOT_SIG1 = 5."); (iii) code comments reference MCMC-free "optimal" ADMM but the benchmark ADMM did not converge (6000-iteration cap); (iv) no output summary of the A/B result is in the repo. Verdict: DROP from paper 1 (22 variants of new weighting/regularisation/mass-prior = the opposite of simple); archive.

**ab_scorecard.py** (inference/, 557 lines, 12-16). 5-pillar scorer for any list of weight vectors (n_orbs x n_variants), streaming all 5 datasets once via libfast_orblib.so in ~45 s: (1) exact per-star -2lnL on hst_pm (total, <30", 30-100", 100-320"), gaia_pm (total, 350-700", 700-2100") and veldist, (2) unweighted diag chi2 per dataset, floored-cell and border-ring shares, LVM chi2/107 with shot sigma 5 km/s, (3) PA-corrected (+14.3 deg) Gaia sigma_R, sigma_T, ratio and inner HST sigma_2D, (4) exact 3D 40-shell, polar-cap (theta 0-11 deg) and per-dataset 2D projected SB errors, (5) DF smoothness (nnz, N_eff=1/sum w^2). Reusable diagnostic, the most defensible of the three. Concerns: PA_DEG=14.3 is hard-coded; the "exact per-star" pillar is a paper-2 statistic; LVM_SHOT_SIG1 = 5 hard-coded (what is it relative to the LVM data?). Not run by me; correctness of exact NLL (`_exact_star_nll_csr`) UNVERIFIED. Verdict: KEEP as a diagnostic, simplify the pillars to what paper 1 reports.

**measure_ncorr.py** (inference/, 405 lines, 12-16). For every aperture of every histogram dataset computes the moment-space Jacobian J = dh/dtheta (2D PM: theta=(mu_x,mu_y,sig_x,sig_y,rho) p=5, +amplitude p=6; 1D: (mu,sig,h3,h4), (mu,sig)), then I_diag = J^T diag(1/e^2) J, I_mult = N J^T diag(1/g) J, I_exact = J^T F_a J (F_a = M^T diag(1/p0^2) M), and kappa = (1/p) tr(I_true^-1 I_diag) (Satterthwaite/Godambe, citing Lindsay 88, Varin+11, Pace+11). Outputs ncorr_godambe.json (80 KB; per-aperture) and ncorr_summary.json. Input dir default on node grid_v2_bench/input. Medians in ncorr_summary.json: hst_pm n_ap 1406, 23x23 grid, 610,822 stars (median 432/aperture), kappa exact mu 21.6 / sigma 41.2 (mult mu 20.6 / sigma 33.5); gaia_pm exact 9.2 / 19.8; veldist exact 4.6 / 7.9; rvs mult 4.2 / 4.8 (exact null: no star file); lvm 1. Issues: (a) a Godambe factor needs sandwich H^-1 J H^-1; using I_true^-1 I_diag assumes I_true is both the true curvature and the true variability: for exact-likelihood moment-space information this is plausible but not shown; (b) the multiplicative (error-free) and exact kappas differ by only 5-25%, so the claim "errors cause it" is not isolated from "histogram cells are correlated by shared stars" (the name N_corr suggests the latter); (c) kappa varies 2x with radius (HST exact sigma-kappa runs 53 in the innermost radial quartile to 44 in the second; see ncorr_summary.json radial_quartiles), so a single global divisor is not defensible; (d) the file sits in inference/ but its provenance for the DYNAMITE statistic is only the P1b/P1c A/B variants. Verdict: NEEDS-TEST and NOT for paper 1; if kept, a standalone paper-2 calibration check with a Monte-Carlo (resample stars) comparison of the diag-chi2 curvature.

## 3. Claims audit

Gemini claims are in TASKS.md (lines 6-32), script docstrings, and JSON.

| claim | verdict | evidence |
|---|---|---|
| 12-model run12_v3_clean wall 144.48 min; 7.96 CPU-h/model mean; 0 failed orbits | VERIFIED | run12_v3_summary.json total_wall_s 8668.99; computed mean int_cpu_h 7.962; failed_T/B 0 on model 0 and 1 (I did not tally all 12 failed fields) |
| d_kin mean -112.4 +- 610.9 (range -1063.9..+1032.7), d_mass -95.2 +- 600.5, Spearman 1.000 | VERIFIED (recomputed) | recomputed mean -112.37, pop-sd 610.9 (sample-sd 638.1), min -1063.9, max +1032.7; d_mass mean -95.2, pop-sd 600.5; Spearman 1 |
| 37.9x fewer DOP853 retries | VERIFIED | mean (retries_ref)/(retries_v3) = 37.90 over 12 models |
| "zero systematic bias", "strictly inside the Legacy jitter" | CONTRADICTED / overstated | the same files show per-model d_kin up to +-1064 and single-model total d_tot ~1089; sigma comparable to jitter, so only "not detectably biased at n=12" is supported; no test at the 3 M_BH extremes |
| "5.69x over dr4grid R2 (13.7 h) and 15.3x over R1 (36.9 h)" | UNVERIFIED | R1/R2 timings not in this repo's untracked data; also compares 64-core 12-model round to different batch sizes |
| Force error 3.0e-7 / 4.0e-7 vs Legacy 1.7e-4 / 3.6e-4 (565x / 896x) | UNVERIFIED | force_err_turbo.txt shows ~1e-13..1e-14 columns at r=10^-3.5; force_err_legacy.txt shows 0.0 in the first rows; I did not parse the maxima; the units/radius range of the quoted maxima need re-derivation |
| NNLS exact-f64, 8.92 min solo (8.4x), KKT gap 1.6e-10..5.7e-8 | UNVERIFIED | nnls_bench.json gives staged gram+admm minutes; not matched to the quoted number; KKT certificates not found in my slice |
| Direct pocoMC infeasible (2,484-16,830 valid models, 20.7-140 d) | UNVERIFIED | planning arithmetic, no run; depends on assumed particle counts |
| log1p warp gives 3.05x lower basin LOO error (5,985 vs 18,286) on N=41 | UNVERIFIED | I only saw N=184 audited LOO (oos_rmse_dy 3347 log1p / 2872 linlog / 3584 linear_basin on 24 test models, linlog best); N=41 file not in untracked set |
| Synthetic 7D validation bias <= 0.10 sigma, logZ -5.91 vs -5.89 | UNVERIFIED | figs/inference_validation/synth_val exists (3 files); not opened |
| dr4grid N=184: M_BH 24,200 (+18,800/-9,100) with hard escape; 16,400 (+20,000/-9,800) kin-only | VERIFIED as numbers in inference_summary.json / audited_linlog/final_audited_summary.json (kin_only_T2000) | but values depend on T=2000 and the escape term; two different summaries (log1p vs linlog) both exist |
| "inferred noise sigma = 880" (TASKS line 23, "confirming our DR4 jitter diagnosis") | CONTRADICTED by later files | inference_summary.json inferred_noise_chi2_at_1k = 81.7; audited_linlog sigma_1k 250-380 |
| N=184 OOS verification: ESS 11.4/24 = 47%, rmse_dy 3,582 | VERIFIED | verification_report.json oos_rmse_dy 3581.6, is_ess_fraction 0.475 |
| M_BH counterfactual slice: kinchi2 549,183 at 100 Msun vs 554,663 at 12,287 Msun, 565,016 at 30,000 | VERIFIED | counterfactual_summary.json; so kinchi2 prefers LOWER M_BH at fixed geometry by 5,480 (difference in kinchi2 only; mass_chi2 also lower, 26,311 vs 35,565 (tot 590,228 - kin 554,663)) |
| "chaotic box-orbit scattering" explains the M_BH preference (Hypothesis B) | UNVERIFIED | diff_cf01_vs_701.py was written to test it; I did not read its conclusion; orb_fracs show 5.1% boxes in 007_001 |
| Grid-v2 Fix 1A+1B+Pareto "causally proves" bias removal | UNVERIFIED / NOT SUPPORTED | benchmark and cf07 audits show admm_success=false, 6000 iterations; max HST SB error 0.93; two audits report unweighted kinchi2 545,975 (fix1a_only) vs 549,183 baseline (not compared like for like) |
| 3-way Goold26 posterior and tidal truncation r_t=2800" | UNVERIFIED physically | code and npz present; r_t=2800" (~ 2.5x tidal radius of omega Cen?) not justified in the files I read |
| kappa=N_corr ~ 20-40 HST | VERIFIED as a computation output | ncorr_summary.json |
| "Kamann profile does not break the Gaia outer wall" | UNVERIFIED | 3 models only, +13,217 kinchi2 for kam01 |
| DPRKN8 integrator is "bit-exact / zero physics change" | CONTRADICTED | e2e summary: delta_kinchi2 +265, delta_chi2_tot +7,079 on identical orbits (Tier 1A only claims bit-exact for threading/pack change, which is consistent with equal chi2 across sp settings) |
| Tier-3A multifidelity viable | CONTRADICTED | LF-HF raw diff mean -44,299 +- 14,100 |
| "Live dr4grid on node-11 untouched" | UNVERIFIED | node-10 tmux session veldist-fitstat created 2026-12-16 05:53; node load 133 at audit time (not mine) |

## 4. Conflicts with standing decisions / simplicity

1. Paper 1 = standard veldist + DYNAMITE chi2. Conflicts: exact per-star scorecard pillar (ab_scorecard), per-aperture kappa weights (ab_gram_study P1b/P1c, measure_ncorr), hp_rescore (fitted exponents p=0.44/0.60/0.45), exact_lane/stretch_* /fine_pack (exact + M/L reuse). All parked for paper 2 by decision.
2. Intrinsic rows stay penalties. Grid v2 Fix 1B replaces the 16,000 intrinsic rows by 40 shell-sum rows plus a shell-relative polar floor and drops 6,800 needle cells. Not equalities, but a changed statistic of the same kind (intrinsic chi2 no longer comparable across versions) and adds an eim floor (test_v2_eim_and_weights.py, bench_tier3b). Needs a user decision.
3. Dataset weights veldist 8, hst_pm 1, lvm 8, gaia_pm 4, rvs 8 ("Pareto"): hand-picked, contradicts "HST statistic must be simple, explainable" and makes kinchi2 not the standard chi2 (weighted ~710k vs unweighted ~546k). The launcher comment says so explicitly.
4. DYNAMITE production = node gprun/prod. Everything here targets dr4std/grid, dr4std/grid_v2 and dynamite-turbo/dynamite-v2 (not gprun/prod). The v3 turbo (new potential, new integrator in v4) changes the production code path; equivalence is only statistical (section 3).
5. Chi2 tempering at T=2000 plus fast-star escape-velocity term, tidal truncation, hard/soft/prior escape modes, GP warps: methodology is much more complex than the standing "simple" principle; the posterior widths are not calibrated.
6. matplotlibrc rule: plt.rcParams.update in plot_inference_diagnostics.py (figure.dpi 150, text.usetex False, font sizes), plot_turbo_validation.py (full style block), plot_2d_kinematic_maps.py (rcParams font/usetex). The other plots say they respect the global rc. Also figure titles are "claims" style in places (not checked).
7. No local compute: all heavy scripts target nodes (good). Plot scripts read local copies under /Users/pesmith/... (light). One potential issue: test_v2_*.py are named like pytest tests and live in experiments/, but are node-only analysis scripts: would break `pytest tests/` only if the collection root includes experiments/ (it does not by default; unchecked).
8. Unpublished data: fast_stars_goold26.ecsv header says only published sources (Goold+26 Table 1, oMEGACat II PMs, Haeberle+24) and the arXiv number cited is 2612.17784. I could not confirm that arXiv number exists (it would have been issued around 2026-12-22+ by my counting of normal monthly volume), and TASKS.md line 1672 says "needs Goold's final RVs (102-star table + final A-L)", which suggests the user holds unpublished final RVs. Confirm that no unpublished value is in the ecsv before committing. I did not quote it.
9. Commit hygiene: uv.lock (645 KB, Nov 17) and .licenses/ are not Gemini outputs; .licenses holds a 179-byte arXiv API terms notice from a 2026-12-14 literature search (no content). Large results (1.2 MB audit json, ~3.8 MB npz in audited_linlog, 8 x ~480 KB) should live outside git or be gitignored.

## 5. Verdict per item

| item | verdict | reason |
|---|---|---|
| turbo v3 validation data + 6 figs + plot_turbo_validation.py | KEEP (after rc fix) | best-evidenced; fix rcParams, re-derive the force-error claim |
| turbo_v4 Tier 1A scripts/patch | NEEDS-TEST | threading fix plausible and bit-exact across sp; no baseline timing in results |
| turbo_v4 DPRKN8 Tier 1B | NEEDS-TEST | 1.6x for +265 kinchi2 / +7,079 chi2: changes physics; decide separately |
| turbo_v4 Tier 3A multifidelity | DROP | LF-HF bias 44k, residual 14k, 6 points |
| turbo_v4 Tier 3B eim floor | NEEDS-TEST | tied to the intrinsic-rows decision |
| speed/dynamite_pocomc.py | SIMPLIFY | only surrogate mode is used |
| active_gp_inference.py + run_dr4grid_inference.sh + run_final_audited_posteriors.py | SIMPLIFY | 2,023-line engine with warps/temps/escape modes; paper 1 needs one posterior with a stated temperature and one justification |
| dr4grid_final_N184, dr4grid_posterior_N64, goold26_posterior_N69 results | KEEP as data (do not commit large npz) | the only DR4 posterior numbers; method not frozen |
| audit_iter6*, counterfactual/diff_cf01 scripts + json | KEEP (archive) | evidence for the M_BH / box-orbit question; conclusion needs user reading |
| gaia_anisotropy_feasibility + results | KEEP (archive) | diagnosis of outer tangential anisotropy; reweighting is a diagnostic only |
| Grid v2 (stage, bench, test_v2_*, Option-B MGE, p4 A/B) | DROP for paper 1 / NEEDS-TEST | non-converged ADMM, weights, new mass-model; decide per-fix on a known-truth test |
| ab_gram_study.py | DROP | 22 variants, kappa-weighted; no recorded outcome |
| ab_scorecard.py | KEEP (SIMPLIFY) | useful 5-pillar diagnostic; strip exact-statistic pillar |
| measure_ncorr.py | NEEDS-TEST (paper 2) | kappa theory unvalidated; do not apply as a divisor |
| kamann_ml/ | DROP | 3 models, worse chi2 at one geometry |
| plot_* scripts in inference/ | SIMPLIFY | fix rcParams (3), regenerate only figures the paper uses |
| top-level stretch/exact/Laplace helpers (diag_solve_one, dump_model_lvm, exact_lane, export_stars_gaia_dr4, fine_pack, hp_rescore, ml_stretch_stardiff, noise_finish, stretch_*) | KEEP, park (paper 2) | consistent with docs/ml-reuse-investigation.md, not paper 1 |
| grid_run.py, mkpack_grid.py, grid_config_dr4std*.yaml | KEEP | the paper-1 candidate grid recipe; confirm configs equal gprun/prod |
| paper_figs/r13_model_profiles.py | KEEP | paper-figure candidate |
| docs/addback-uncertainty.md, hst-covariance-audit.md, row-accuracy-diagnostics.md (untracked docs) | out of my section | (hst-covariance-audit header lists a Woodbury Gram-downdate blueprint; its numbers not checked) |
| uv.lock, .licenses/ | user decision | not Gemini work product |

## 6. Open questions for the user

1. Is Grid v2 (shell rows, Pareto weights, Option-B M/L) wanted for paper 1, given it changes the intrinsic-mass statistic and dataset weights? Default: no.
2. Keep the GP+pocoMC posterior as the paper-1 inference route, and if so with which temperature, escape term and warp? Currently several scenario sets exist and the widths depend on T.
3. Is arXiv 2612.17784 / the Goold+26 table in fast_stars_goold26.ecsv fully public (I could not confirm), and may that ecsv be committed?
4. Should DPRKN8 (1.6x, +265 kinchi2) or the Tier-1A thread fix go into the production dynamite fork, or stay as benchmarks?
5. The turbo/v2 node repos (dynamite-turbo e7596e8, dynamite-v2 e704537) and active_gp_inference_v2.py are not in this repo or pushed; where should they live?
6. Is the N_corr/kappa idea (HST kappa ~20-40) to be pursued in paper 2, or dropped?
7. Which of the figure sets (turbo_validation, inference_validation, grid_v2_figs, dynamite_analysis_plots_N64) are wanted for papers, if any?

What I did not check: contents of 6 of the ~85 JSON files beyond the headline fields, the 140+ PNG/PDF figures visually, the grid_config yamls vs gprun/prod, the correctness of the exact per-star NLL or the GP code, force-error maxima, the diff_cf01 conclusion, the TIER roadmap, and node-side logs for any ongoing job (node-10 load average 133 at 18:02 is not from my commands).
