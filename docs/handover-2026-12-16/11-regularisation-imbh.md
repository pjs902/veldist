# 11 — Orbit-weight regularisation and the IMBH result (audit, 2026-12-16)

Scope: everything Gemini (session 93ff92ad, 12-13..12-16) did on DYNAMITE orbit-weight regularisation and its effect on M_BH, checked against the code, the saved JSONs, the node logs and the transcript. Numbers below were read from the files named; nothing was re-solved. Δχ² always means χ²_kin(low M_BH) − χ²_kin(high M_BH), unweighted and without the regulariser, so a positive value favours the IMBH.

## Verdict

The hypothesis as summarised is **not supported by the data on disk**. Each part:

1. **"The existing regulariser biased the IMBH result": mostly contradicted (provisional).** On the one controlled pair (cf01 at 100 M☉ vs 007_001 at 12.3k M☉, fixed q, p, u, ML and sBH), replacing the production ridge with a uniform ridge moved Δχ² by **+1,178** (−5,480 → −4,302), with both solves unconverged. That is ~22% of the original −5,480 and comparable in size to the library-realisation noise σ_Δ. It is a deterministic shift on the same two libraries, so σ_Δ does not set its significance. Most of the shift, **+4,231** (−4,302 → −72), came from changing the **3D intrinsic-mass constraint rows** (Fix 1B: the 1%-per-cell constraint on cells as small as ~1e-12 replaced by 40 shell rows plus outer cells). That is a mass error model, not a DF regulariser. The split depends on the order in which the two changes were made, and the production ridge's per-orbit strength is set by those same tiny-cell rows, so the two are not separable. The missing cell (production ridge with Fix 1B rows) is in the prepared test.
2. **"Pearson/quadratic-KL does not bias M_BH and gives a clean ~2e4 M☉ detection": unverified.** No χ² for any KL-regularised solve exists yet; the A/B jobs score only at the end. Every IMBH-favouring number (+11,689; +13,886 in HST) was obtained with the *uniform_w* ridge (μ = 1e5), which is effectively no regularisation. That run also used Pareto dataset weights, a different sBH, a different Fortran/qgrid, and an **unconverged** M_BH = 100 model. Only two masses were tested (100 and 20,000), so no M_BH location has been measured.
3. **"Pearson-KL makes ADMM converge fast": half true.** On bench_01 (20k) it converged in 2,940 iterations where the control did not converge in 4,500. On bench_00 (100) the same variant **did not converge** in 4,000 iterations.
4. **The quadratic-KL form is principled.** It is the second-order expansion of the maximum-entropy/KL penalty and is invariant under orbit-grid refinement. The prior should be the luminous mass already in the model (M_rad), not the floored, M_BH-dependent Eddington prior. λ must be fixed before looking at M_BH. Adopting it does not by itself establish an IMBH.

For paper 1, regularisation is a secondary lever. The lever that moved the IMBH discriminator by ~4k is the formulation of the intrinsic-mass constraints. The sign flip to +11.7k is confounded with at least seven simultaneous changes, of which the sBH concentration is the largest demonstrated lever (cf05/cf06); nothing yet isolates which change caused it. The decisive test is prepared in `$W/audit_reg/` (section 5).

## 1. What each run actually used (Q1)

| setup | regulariser as coded | physical penalty | source |
|---|---|---|---|
| **Production Grid v1** (dr4std/grid, 184 models; turbo = pjs902/dynamite feature/turbo-round, legacy = dynamite-6aa90a7) | `ridge_lambda: 0.03` → `_apply_diagonal_ridge` adds 0.03·mean(diag P) = 0.03 to the **column-normalised** P | **0.03 Σ_j G_jj w_j²**, where G_jj = Σ_i (A_ij/σ_i)² sums kinematic, SB **and intrinsic-mass** rows | `dr4std/grid/config.yaml:244`; `weight_solvers.py:200-216,1717-1729` (turbo-round); same function in `dynamite-6aa90a7/dynamite/weight_solvers.py:199`; `ridge: lambda=0.03` lines in `logs/dr4grid.log` and the Dec-12 dr4std/grid logs |
| counterfactuals cf01..cf06 (batch_d5494) | same, 0.03 | same | `batch_d5494/config_cf.yaml` |
| Grid-v2 bench (bench_00/01/02) | `ridge_mode: uniform_w`, μ = 1e5, cap 10 | μ Σ w_j² ≈ 107–114, i.e. **0.016% of the objective**, effectively unregularised; plus Pareto weights (8,1,8,4,8), shell_plus_outer_polar mass rows, rho 0.1, tol 5e-8, 6,000 iterations max | `grid_v2_bench/config_bench_v2.yaml`; `benchmark_v2_audit.json` |
| Grid v2 (staged, not launched) | uniform_w, μ = 1e5 | as above; rho 0.3, tol 1e-7 | `grid_v2/config_v2.yaml` |
| A/B ab_gram (running) | ctrl = uniform_w; P2 = λΣw²/p with p from M_rad or a floored Eddington M_Edd(E), λ ∈ {50, 200, 1000}; intra-shell Laplacian | added to the raw Gram before normalisation | `ab_gram_study.py:595-710` |

Notes:
- The production ridge is described in its own docstring as "Vasiliev Eq. 7", but it is not. It is a data-weighted (Levenberg–Marquardt-type) ridge, and its strength per orbit changes whenever any error bar or constraint row changes. Gemini's adversarial auditor found this (transcript step 6191; `gemini-scratch/audit_20261215/ADVERSARIAL_EIM_PHYSICS_AUDIT.md` §1). **VERIFIED** by reading the code (the selftest in `audit_reg.py` checks the algebra).
- DYNAMITE's own Fortran `regularisation` key is absent from these configs. The dev_tests configs set it to 0. I did not check its default when the key is absent; I assume it is unused on the ADMM Gram path.

## 2. Evidence table (Q2, Q4)

All cf rows are at **fixed** q = 0.472, p = 0.961, u = 0.9997, ML = 2.915, fM_sBH = 1.96, fr_sBH = 0.72 (counterfactual_summary.json). Nothing below re-optimises those parameters.

| claim | source | number | status |
|---|---|---|---|
| Grid v1 at fixed geometry prefers M_BH = 100 over 12.3k | `inference/counterfactual_summary.json` | χ²_kin 549,182.6 vs 554,663.0 → Δ = **−5,480.4**; mass χ² 26,311 vs 35,565 | VERIFIED (fixed nuisances, out-of-prior M = 100) |
| …split by dataset: inner HST favours the IMBH, outer HST and Gaia do not | `inference/diff_cf01_vs_701.json` | HST R < 100″: **+3,170**; HST 100–320″: **−5,776**; Gaia PM: **−2,261**; intrinsic-mass χ²: −9,182 for cf01 | VERIFIED (my sums of the ring values) |
| Production ridge imposes a "+6,177 tax" against the IMBH that "alone exceeds" the −5,480 | EIM audit §1.3 | penalty value 20,892 vs 14,716, evaluated at each model's own baseline weights | **CONTRADICTED as an effect on Δ.** It is a penalty value, not a re-optimised Δχ². The re-solved effect is +1,178 (next row). |
| Swapping to a uniform ridge (Fix 1A) | `grid_v2_figs/v2_fix1ab_proof.json` | 545,975.1 − 550,277.4 = **−4,302**; shift **+1,178**; both ADMM unconverged (6,000 iterations, r_pri 0.9e-6 / 1.1e-6) | VERIFIED number; convergence caveat |
| Fix 1A + Fix 1B (40 shell rows, inner r < 15″ cells dropped, outer polar floor) | same | 524,888.4 − 524,959.9 = **−71.5**; shift **+4,231**; the rho = 0.1 rerun (r_pri 3e-8) agrees to 0.01 | VERIFIED. This is a **tie**, not an IMBH preference, at fixed nuisances. Both χ²_kin drop by ~25k because the mass constraints were loosened: under the old 1%-per-cell metric, mass χ² rises from 2.4e4 to 7.8e7. Inner angular structure (r < 15″) is now unconstrained; not checked whether it stays round. |
| Fix 1A + 1B + Pareto weights | same | 541,991.6 − 543,007.7 = **−1,016** (unweighted) | VERIFIED; the 007_001 solve is unconverged |
| eim_floor_1e6 "erases 99.6% of the bias" (−22.5) | transcript step 6177 | −22.5 | Number UNVERIFIED (JSON not inspected). Superseded: the auditor showed the floor lets the inner shells reach **951–2,147×** the MGE mass (EIM audit §2.2), so the result is rejected. |
| "Grid v1 −5,480 anti-IMBH bias reversed by +17,170" | transcript step 7516; `benchmark_v2_audit.json` | bench_00 546,293.4 vs bench_01 534,604.0 → **+11,689** unweighted (+4,327 in the Pareto-weighted objective actually minimised) | **CONTRADICTED as an attribution.** The two pairs differ in M_BH (12.3k → 20k), sBH (fM 1.96 → 1.0, fr 0.72 → 1.0), Fortran (turbo → v2), qgrid (20×20 → 8×8), mass rows, ridge and dataset weights. bench_00 is **unconverged** (6,000 iterations, r_pri 3.9e-7 vs tol 5e-8); bench_01 converged (4,005). An unconverged solve can only have a higher χ², which favours the IMBH, but the rho check in the Fix 1A + 1B row (r_pri 1e-7 vs 3e-8 changed χ² by 0.01) suggests this is immaterial to +11.7k. The convergence caveat is strongest for fix1a_only (r_pri ~1e-6). |
| sBH concentration alone moves χ²_kin by ≥ the whole effect | `counterfactual_summary.json` cf05, cf06 | fM 1.96 → 2.5: **+6,678**; → 3.0: **+19,545** (same M_BH) | VERIFIED; the IMBH/sBH degeneracy, which the M_BH discriminator must marginalise |
| HST favours 20k under the exact per-star likelihood | `grid_v2_figs/stage0_baseline.json`; step 7797 | diagonal χ²: HST **+13,886**, Gaia −2,004; exact per-star −2 ln L: HST **+2,980**, Gaia −64 (diagonal over-confident ~4.7× in HST) | Diagonal VERIFIED from the JSON; the exact per-star values are quoted from step 7797 and not re-read. Same unconverged bench_00 and uniform_w ridge. |
| Kinematics-only free-parameter posterior (Grid v1, production ridge) | `dr4grid_final_N184/audited_linlog/final_audited_summary.json` kin_only_T2000 | M_BH q16/50/84 = **6.6k / 16.4k / 36.5k** (marginalised 4.5k / 12.8k / 36.0k) | VERIFIED; widths set by T = 2000, not by the data (07-priorities B4). Under the "biased" ridge the free fit does not push M_BH to zero. The user's 12-14 remark that the corner plot without the v_esc term "would indicate no IMBH support" points the other way. Both stand as recorded. |
| Chaotic box-orbit scattering explains the outer anti-IMBH pull | paper draft; step 6032; EIM audit Hypothesis C | retry counts, "6,800 cells hold 0.022% of light", "−8,036 spill" | **UNVERIFIED.** No reproducible source for the mechanism numbers (05-papers.md). A simpler supported reading: the 1%-per-cell constraint on ~1e-12-mass cells is noise-dominated. Tier 3B gave **23.5k** of intrinsic-mass χ² jitter between two seeds at fixed parameters (step 4231), and removing those cells (Fix 1B) cut the outer-HST anti-IMBH term from −5,506 to −2,029. The residual outer HST (−2,029) and Gaia (−2,201) are unexplained at fixed nuisances. |
| Pearson-KL converges, control does not | `$W/logs/ab_gram_b0{0,1}_r2.log`, `ab_proto/wave1/*_solve_meta.json` (read 19:13 UTC) | b01: ctrl unconverged at 4,500; pkl_edd_200 optimal 2,940; pkl_rad_200 3,628; lap_200 1,474. **b00: ctrl unconverged 4,500; pkl_edd_200 unconverged 4,000** | PARTLY CONTRADICTED (b01 only). The ctrl cap (4,500) differs from the variants' cap (4,000). |
| Pearson-KL leaves M_BH unbiased / gives a clean 2e4 detection | none | no scored KL solve exists; scorecards are written only after all 12 variants | **UNVERIFIED.** b00 has 10 solves left at ~25 min each, then scoring: expect results around 01:00–03:00 UTC 12-17. |
| ADMM 50 min → 5 min with P2 | auditor 2 (step 7676) | 605 s / 2,940 iterations on b01; unconverged on b00 | CONTRADICTED |

**Noise floor (Q4).** No direct measurement of σ(Δχ²) between seed replicas exists. The available numbers measure different things:
- one seed pair at dithering = 1: |Δχ²_kin| = 474.5 (step 4231);
- one legacy replica pair: −1,302 (step 3270);
- turbo-vs-legacy scatter: sd 611 over 12 models. This is code plus realisation scatter, not seed noise;
- GP-inferred σ: 370 (N = 184, linlog), 498–880 (earlier).

For a difference of two independent libraries, σ_Δ ≈ √2·σ ≈ **0.7–1.8k**. This is inferred, not measured, and only under the production ridge and mass rows; it is UNVERIFIED for any other regulariser.

On that scale:
- the regulariser effect (+1.2k) is about one σ_Δ;
- the mass-row effect (+4.2k) is a few σ_Δ;
- the +11.7k bench difference is many σ_Δ but confounded (row above). In the exact per-star metric it is +2,980 in HST, whose noise scale is unknown.

## 3. The principled regulariser (Q3)

**Derivation.** Let w be orbit weights on the simplex (Σw = 1, enforced by DYNAMITE's total-mass row) and p a prior with Σp = 1. Write w = p(1+δ) with Σpδ = 0. Then

KL(w‖p) = Σ w ln(w/p) = Σ p(1+δ)ln(1+δ) = ½ Σ pδ² + O(δ³), and Σ w²/p = 1 + Σ pδ²,

so **KL ≈ ½(Σ_k w_k²/p_k − 1)**, half the Pearson χ² divergence. Adding λ Σ w_k²/p_k to χ² is the quadratic (Gaussian) form of the maximum-entropy penalty of Richstone & Tremaine (1988), which Gebhardt et al. (2003) and the Thomas et al. (2004 →) codes use in its exact form. It is a diagonal ridge, so the problem stays a convex QP, which is what ADMM needs. Caveat: NNLS optima are sparse (5–8% of orbits non-zero, `stage0_baseline.json`), far from p, so this is a quadratic penalty with a maximum-entropy pedigree, not an approximation to it at the solution.

**Grid-refinement invariance.** Split orbit k into m copies with w_k/m and p_k/m each: Σw²/p is unchanged. By contrast:
- the auditor's "(b1)" form Σ(w/p)² grows by a factor m;
- a fixed μΣw² (uniform_w) shrinks by m;
- the production 0.03 ΣG_jj w² shrinks by m, *and* changes whenever an error bar or constraint row changes.

A flat prior p = 1/N gives λNΣw², so uniform_w *is* the quadratic KL to a flat prior, but only if μ scales with N. All three statements are checked by `audit_reg.py --selftest`.

**Prior.** Use p_k = M_rad(E_k)/n_orbits-per-shell: the luminous mass of the orbit's energy shell (`datfil/mass_radmass.ecsv`), spread evenly over that shell's orbits. This prior:
- adds no physics beyond the MGE already fitted;
- is independent of M_BH, sBH and ML, so the regulariser cannot itself carry an M_BH signal. VERIFIED: `datfil/mass_radmass.ecsv` is byte-identical between cf01 and 007_001, and between bench_00 and bench_01 (md5). The two pairs differ by ~4e-5 relative, from different input setups;
- agrees with the mass constraints, so the two do not fight.

The Eddington M_Edd(E) prior in `ab_gram_study.py:177` assumes a spherical isotropic DF, depends on M_BH and sBH through Ψ, and needed two ad hoc floors (1e-5 per shell, and **0.25·M_rad, added at 17:37 after seeing bench_01's outer-shell weights**, step 7801). It fails the simplicity and no-tuning tests. Floor for the outer shells: keep the existing `mass_radmass` with the 1e-5 floor. The tail cap m_rad[−1] ≥ 0.01 in `ab_gram_study.py:816` is a choice to state or drop; it is untested. For comparability, `audit_reg.py` keeps it.

**Standard practice.** Maximum entropy weighted to phase-space volume (Richstone & Tremaine 1988; Gebhardt et al. 2003; Thomas et al.) with the strength α chosen by model selection: Lipka & Thomas (2021) show optimal smoothing matters for unbiased results; Thomas & Lipka (2022, MNRAS 514, 6203) choose it per model by minimising AIC_p = χ² + 2m_eff. FORSTAND (Vasiliev & Valluri 2020, ApJ 889, 39) penalises deviations from prior weights (uniform M/N_orb in their sampling), and its λ tightens Υ and M• constraints. The Leiden triaxial code (van den Bosch et al. 2008, DYNAMITE's ancestor) used linear smoothing between neighbouring orbits; the DYNAMITE configs here have `regularisation: 0`. ADS was unavailable: the Thomas & Lipka and Vasiliev & Valluri descriptions come from secondary sources found by web search, the rest is from memory. **Check the exact equations before citing.**

**λ rule (no tuning on M_BH).** Fix one global λ for the whole grid before any M_BH comparison is read:
1. the smallest λ from a decade grid {1, 10, 100} at which ADMM converges (rho 0.1, tol 5e-8) on all test models;
2. the regulariser value at the solution is ≲ σ_Δ (~1k). A "1% of χ²_kin" cap would allow ~5k, larger than every Δ here. Expected values on this grid: flat ≈ 50 / 500 / 5,000 and rad ≈ 22 / 220 / 2,200 for λ = 1 / 10 / 100, using D_P = NΣw² ≈ 51 and Σw²/p ≈ 22 at bench_01;
3. then *test* (not choose) a plateau: Δχ² changes by less than σ_Δ between λ/10 and λ.

If there is no plateau, the M_BH result is regulariser-driven and must be reported that way. The per-model AIC_p route (Thomas & Lipka) is the referee-proof alternative, but it needs m_eff (a trace of the hat matrix) per model, which puts it in paper 2.

**Paragraph for the paper.** *"Orbit weights are found by minimising χ² + λ Σ_k w_k²/p_k subject to w_k ≥ 0 and the mass constraints, where p_k is the luminous mass of orbit k's energy shell divided by the number of orbits in that shell. The penalty is the second-order expansion of the relative entropy Σ w ln(w/p) used in maximum-entropy Schwarzschild models (Richstone & Tremaine 1988; Gebhardt et al. 2003). It does not depend on the potential parameters, is unchanged under refinement of the orbit grid, and keeps the problem a convex quadratic program. We fix λ = ⟨value⟩ for all models, the smallest value for which the solver converges, at which the penalty is below the library-realisation noise in χ²; increasing or decreasing λ by a factor of 10 changes Δχ² between the best IMBH and no-IMBH models by less than the library-realisation noise (⟨σ_Δ⟩)."* The last clause is only usable after section 5 passes.

## 4. Robustness of a ~2e4 M☉ detection (Q4)

Not established, for four reasons:
1. No regulariser except the uniform ridge (about none) has a scored Δχ² at 20k.
2. Only M_BH ∈ {100, 20,000} were solved at the bench settings, and only at fixed nuisances with fM_sBH = 1.0. The Grid-v1 pair at fM = 1.96 gave −72 to −5,480, depending on the mass rows. The Grid-v1 counterfactual slice at fixed nuisances is monotone in M_BH (100 → 3.2k → 5.5k → 12.3k → 30k: χ²_kin 549.2k → 550.6k → 551.8k → 554.7k → 565.0k) and has no interior minimum.
3. The IMBH-favouring bench pair has an unconverged low-mass model.
4. No seed-replica Δ exists to set the noise scale.

The one location estimate (kin-only GP median 16.4k, tempered) comes from the *production* ridge, which the hypothesis says is biased against the IMBH.

## 5. Decisive minimal test (prepared, not launched)

`$W/audit_reg/` (W = /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat):
- `audit_reg.py`: one model per run. It reuses `ab_gram_study.build_component_cache` and solves 10 variants with **unit dataset weights** and one tight ADMM setting (rho 0.1, tol 5e-8, max 20,000 iterations). Variants are mass rows {prod = production 1% qgrid, fix1b} × regulariser {col003 = production, flat-KL λ ∈ {1, 10, 100}, rad-KL λ ∈ {1, 10, 100}}:
  - prod_col003 is the **reproduction gate**: the sum of its five unweighted kinematic χ² (ab_scorecard `chi2_unw`, SB excluded) must match the saved all_models kinchi2, which also excludes SB: 554,663.0 (007_001; the per-set tags in `diff_cf01_vs_701.json` sum to 555,648.2 = 554,663.0 + pm_chi2 985.3) and 549,182.6 (cf01), to within ~100. `summarise.py` prints PASS/FAIL when given the two saved values;
  - **fix1b_col003** is the cell nobody ran: it shows whether the ridge form matters once the tiny cells are gone.

  Scoring uses ab_scorecard. `--selftest` passes on node-10 with ENV_mkl python.
- `summarise.py LOW HIGH`: Δχ² per variant and dataset, with unconverged pairs flagged.
- `run_audit_reg.sh`: refuses to run without `--go`. It launches pair A (cf01 + 007_001); pair B (bench_00 + bench_01) is commented in for a second node. It states the gate and the seed-replica step (`dr4std/inv/fix_interp/run_one_v3.py --seed 4243` on bench_00/01, then rerun).

Footprint, estimated from the ab_gram logs, not measured for this script:
- cache build 10–21 min per model at ~56 GB peak RSS (as ab_gram; dropping the P1b/P1c Grams afterwards does not lower the peak), plus ~6 GB for the full qgrid matrix and 16 GB per solve, so **~80 GB peak**;
- solves 5–26 min each when they converge, worst case ~70 min at the 20,000-iteration cap;
- scoring 0.5–1.2 h;
- **≈ 4–8 h per model, worst case ~12 h**, 4 models on 2 nodes.

The seed replicas add two orbit integrations (~1–2 h each on 48–64 cores). Read the result as follows:
- Δχ² changes across the regularisers by less than σ_Δ → the regulariser question is closed, and the simplest documented choice (rad-KL, fixed λ) costs nothing scientifically;
- Δχ² moves with λ → no M_BH claim without per-model λ selection (AIC_p).

Separately, the user must decide on the mass rows (prod vs fix1b): that is the ~4k lever.

Harvest of the running A/B jobs: use only variants converged in **both** b00 and b01, compare unweighted χ²_kin, and remember that their ctrl uses Pareto weights (not allowed under the no-ad-hoc-weights rule) and different ADMM settings from the saved benchmark.

## A/B result (2026-12-17 00:15 UTC): IMBH Δχ² per variant, bench_00 (M_BH 100) − bench_01 (M_BH 2e4), same geometry, unweighted per-dataset chi2 (positive favours the IMBH)
| variant | HST PM | Gaia PM | MUSE | LVM | RVS | total | exact per-star −2lnL HST |
|---|---|---|---|---|---|---|---|
| 00_ctrl_pareto_unifw | 13887 | -2005 | -142 | 42 | -92 | **11689** | 2978 |
| 05_p2_pkl_edd_200 | 13857 | -1996 | -148 | 42 | -92 | **11664** | 3075 |
| 07_p2_lap_200 | 13783 | -1999 | -147 | 42 | -94 | **11585** | 3179 |
| 02_p2_pkl_rad_200 | 13904 | -1998 | -146 | 42 | -93 | **11709** | 3397 |
| 11_p3_polar_only | 13693 | -2090 | -132 | 37 | -89 | **11419** | 3015 |
| 13_p1a_scalar_lvmfix | 15340 | -2561 | -125 | 39 | -100 | **12594** | 3295 |
| 15_p1b_perap | 16333 | -3058 | -120 | 31 | -92 | **13094** | 3519 |
| 16_p1c_floor05 | 14511 | -3808 | -132 | 44 | -72 | **10543** | 3208 |
| 14_p1a_scalar_nolvmfix | 15460 | -2436 | -119 | 30 | -109 | **12825** | 3139 |
| 17_int_p1b_edd_p3a | 13834 | -2884 | -84 | 15 | -87 | **10795** | 3219 |
| 19_int_p1b_lap_p3a | 13714 | -2872 | -81 | 14 | -87 | **10689** | 3197 |
| 09_p3_a_med | 12422 | -2242 | -113 | 23 | -80 | **10012** | 3146 |

Reading:
- **The regulariser does not move the IMBH signal**: control (uniform ridge) 11,689; quadratic-KL with Eddington prior 11,664; Laplacian 11,585; quadratic-KL with M_rad prior 11,709. Spread ±60, far below realisation noise.
- The signal is HST (+13.8k diagonal; +3.0–3.4k exact per-star likelihood, i.e. diagonal over-states by ~4×). Gaia PM prefers the low-mass model (−2.0k).
- Dataset weighting and mass-row variants move it more (10.0k–13.1k), regularisers do not.
- Caveats: one model pair at fixed geometry; realisation noise per model ~3k kinchi2 (σ_Δ ≈ 4k), so this pair alone is ~3σ; conditioning did NOT improve universally — every bench_00 solve hit the iteration cap, only some bench_01 solves converged (00_ctrl_pareto_unifw: b01 unknown (4500), b00 unknown (4500); 05_p2_pkl_edd_200: b01 optimal (2940), b00 unknown (4000); 07_p2_lap_200: b01 optimal (1474), b00 unknown (4000); 02_p2_pkl_rad_200: b01 optimal (3628), b00 unknown (4000); 11_p3_polar_only: b01 optimal (3005), b00 unknown (4000); 13_p1a_scalar_lvmfix: b01 optimal (3746), b00 unknown (4000); 15_p1b_perap: b01 optimal (3958), b00 unknown (4000); 16_p1c_floor05: b01 optimal (3892), b00 unknown (4000); 14_p1a_scalar_nolvmfix: b01 optimal (3838), b00 unknown (4000); 17_int_p1b_edd_p3a: b01 unknown (4000), b00 unknown (4000); 19_int_p1b_lap_p3a: b01 unknown (4000), b00 unknown (4000); 09_p3_a_med: b01 unknown (4000), b00 unknown (4000)).
