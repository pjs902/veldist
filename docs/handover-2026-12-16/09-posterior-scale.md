# 09 — Posterior scale for paper 1 (2026-12-16)

Owner: this file only. Nothing committed. Scope: why the M_BH posterior widths are set by a temperature T,
what would replace T, what has to be measured first, and how the M_BH numbers would change.
Notation: χ² = DYNAMITE kinchi2 (diagonal histogram χ² summed over the five kinematic sets), dy = χ² − min χ².

**Summary**
1. In every posterior run so far, T was a constant: 2000 for N=64/184 and the audited suite, and in effect
   3000 for grid v2. The "T = max(T_floor, 1.5 σ_mc)" rule never decided T. T sets the width and also steered
   which models were run (active-learning targets and the stop gate).
2. σ_mc, the library-realisation noise of χ², has never been measured in the posterior basin. The quoted
   82 / 250–380 / 592 / 880 are GP fits or have no source. The only direct production-code seed replicas
   give 1.5k (one pair) and about 2.5–3k (one low-q model). Both models are far outside the basin.
3. Recommendation: drop T. Keep ln L = −χ²/(2κ), with **one global κ** measured by calibrating the diagonal χ²
   against the exact per-star likelihood on production solves. Put σ_mc, measured from seed replicas, into the
   GP as **fixed** observation noise, and average the normalised posterior over joint GP draws.
   Use no per-dataset factors.
4. Two regimes, both measured on the current grid:
   - **Now (surrogate-limited).** Every GP draw's posterior is a single point (per-draw ESS = 1). The M_BH
     posterior is the spread of each draw's minimum, it is the same for κ = 1–40, and it is set by grid
     coverage.
   - **Converged (data-limited, GP mean only).** The width is set by κ: M_BH ×/1.016 (κ=1), ×/1.034 (κ=4.7),
     ×/1.10 (κ=40), ×/1.75 (κ = √(2N) = 1263), ×/2.0 (T = 2000).
   So a principled κ gives a statistical error of a few percent once the grid is dense. That is not plausible
   as the total error (centre choice alone moves M_BH ~50%). **User decision:** either quote the κ-scaled
   statistical width plus an explicit systematic term, or adopt the van den Bosch & van de Ven √(2N) convention.
5. Effect on M_BH now: kinematics alone do not resolve M_BH below about 10–15k on this grid, because the
   low-mass basin is unsampled. Neither a detection nor a limit is established until the grid is filled (C4).
   The 24.2k / 31.4k medians rest on a soft escape prior weighed against kinematics divided by 2T, and they
   do not survive.

---

## (a) What the pipeline does now, and every place T enters

### Files and versions (md5 checked 2026-12-16)
| file | md5 | note |
|---|---|---|
| node `$W/dr4std/inference/active_gp_inference.py` | b5ffd9e7… | v1. Produced N=64, N=184. Identical to `experiments/fitstat/node_workspace/dr4std/inference/active_gp_inference.py`. Line numbers below refer to this file |
| node `$W/dr4std/inference/active_gp_inference_v2.py` | bb1e07bee… | v2 (noise priors and floor, wall GP). Used by grid_v2 (not launched) |
| `experiments/fitstat/inference/active_gp_inference.py` (repo) | bb1e07bee… | **is v2 under the v1 name**. Do not cite its line numbers as v1 |
| `experiments/fitstat/inference/run_final_audited_posteriors.py` (repo only, not on node) | bee6e43f… | produced `dr4grid_final_N184/audited_linlog` and node `final_audited_posteriors/` |

### The likelihood
The posterior is surrogate pocoMC with log L = −0.5·dy_GP(θ)/T + extra_lp(θ) (v1 :645, :658).
- dy_GP is the GP mean, mapped back from the warped space (log1p, warp scale 2000).
- extra_lp is the fast-star escape term (:263–285). It is **not** divided by T. In hard mode it is a cut; in
  prior mode it is added as log P_bound.
- The GP's observation noise is learned by plain maximum likelihood. :380 sets
  `GaussianLikelihood(noise_constraint=GreaterThan(1e-4))` with no prior. The noise is reported in
  χ² units at dy = 1000 (:389–390), but because of the warp, a constant noise in g corresponds to χ² noise
  that grows with dy.
- After sampling, a GP-epistemic reweighting (:686–700) importance-reweights a cloud of up to 1024 samples
  under 64–128 joint GP draws, again with ÷T.

### Every place T enters (v1)
| line | role |
|---|---|
| 514 | BAPE acquisition: `log_p = -0.5*dy_grid/chi2_temp`, which decides **which models get run** |
| 645, 658 | surrogate log-likelihood ÷T (sets the posterior widths) |
| 692–700 | epistemic reweighting log r = −0.5(dy_draw − dy_mean)/T |
| 740–741 | diagnostics epi/noise and epi/T |
| 745–746 | `logZ_abs = logZ − 0.5·y_min/T`; every logZ scales with 1/T |
| 1079 | Phase-1 exploration at T = max(4000, 4σ_GP) |
| 1268 | dry-run T |
| 1311–1316 | Phase-2 T: `--chi2-temp` if > 0, else max(temp_floor, 1.5·σ_GP@1k) |
| 1332 | **stop gate** epi/T ≤ 0.4, which decides **when the grid stops** |
| 1402 | BAPE candidate cloud at 2T |
| 1416 | BAPE batch selection at T |
| 1469 | Phase-3 final posterior T |
| 1528 | Phase-4 out-of-sample importance weights ÷T |
| 1668–1670 | defaults `--chi2-temp 2000`, `--temp-floor 1000` |

v2 has the same structure at 762, 893, 939, 1337, 1556, 1604–1608, 1703 (2T), 1717, 1774, 1835, and 1980–1982,
plus `--gp-noise-floor 250` (1978) and a gamma noise prior (592–593).

### What T actually was
- **N=64 / N=184 production:** `run_dr4grid_inference.sh:57 --chi2-temp 2000.0`. The 1.5·σ rule was never
  used. The saved summary has `chi2_temp 2000` and `inferred_noise_chi2_at_1k 81.7`
  (`dr4grid_final_N184/inference_summary.json`).
- **Audited suite:** `run_final_audited_posteriors.py:281–290` uses T = 2000 for six scenarios and
  1000 / 4000 for two. `_temp_reweight_summary` (:178–187) reweights to T ∈ {600, 1000, 1263.4, 2000, 4000}.
  The GP noise floor is 250 (:225, :259).
- **Grid v2 (staged):** `grid_v2/run_dr4grid_v2.sh:21–22` passes `--chi2-temp 0 --temp-floor 3000`.
  With σ_GP floored at 250, 1.5·σ exceeds 3000 only if σ_GP > 2000, so in practice T = 3000.

So T is a constant chosen by hand. It sets the posterior widths, the logZ values, the relative weight of the
fast-star term, and, through :514/:1332, which models were run.

---

## (b) A principled replacement

### Two separate things are folded into T
1. **Library noise.** Each χ² evaluation is one realisation of a chaotic orbit library:
   χ²_obs(θ) = f(θ) + ε, with ε ~ N(0, σ_mc²) and independent between grid points, since every point has its
   own library. That is observation noise on the *function*. Its standard treatment is a GP nugget fixed from
   replicate runs (stochastic-simulator emulation; Baker et al. 2022, Stat. Sci. 37, 64). It is not a reason
   to flatten the likelihood. The rule "T = 1.5·σ_mc" treats noise in f as if it were flatness of L.
2. **Over-confidence of the diagonal χ².** Histogram cells are correlated: they are deconvolved
   histograms, and about 64% of HST cells sit at the floor (`ncorr_summary.json` floor_cell_frac median 0.64).
   So −χ²/2 is an independence (composite) log-likelihood. The standard fix is the
   **magnitude adjustment** ℓ_adj = ℓ_c/κ with κ = tr(H⁻¹J)/p, where H is the sensitivity matrix and J the
   variability matrix (Pauli, Racugno & Ventura 2011, Stat. Sin. 21, 149; Ribatet, Cooley & Davison 2012,
   Stat. Sin. 22, 813; review Varin, Reid & Firth 2011, Stat. Sin. 21, 5).

These are different objects:
- σ_mc lives in the GP, in χ² units.
- κ divides the likelihood.
- Changing κ does not change the signal-to-noise of any model contrast. Only the part of the width that comes
  from the data depends on κ.

Strictly, the magnitude adjustment needs J, the variance of the χ² score over data realisations. The
practical estimate proposed in C2 is different: a **calibration against the full likelihood**, κ = the slope
of Δχ²_diag against Δ(−2lnL_exact) across model pairs. It scales χ² so that its differences match those of
the per-star likelihood, which is the likelihood we would use if it were affordable.

### Recommended (simplest principled form)
- ln L(θ) = −f(θ)/(2κ) + ln P_bound(θ). No T. One global κ from C2 (HST carries 88% of χ²). No per-dataset factors.
- f is the GP latent function. The GP observation noise is **fixed** (not learned) at σ_mc measured from seed
  replicas (C1).
- Posterior = E_f[ L_f(θ)·prior / Z_f ] over joint GP draws, each draw normalised. This is what
  `w_marg` (:686–700) already computes, with T → κ and the draws evaluated on a candidate set rather than
  by reweighting one cloud (see C3).
- Convergence criterion: median per-draw ESS ≫ 1. Only then is the width set by the data rather than by the
  surrogate. Below that, adding models narrows the error bar, and the paper must say the result is
  surrogate-limited.
- T survives only as a **design** device in BAPE and Phase-1 exploration (:514, :1079, :1402). It never
  enters a reported posterior.

Paper text (draft, valid only once per-draw ESS ≫ 1 at the final N): "Orbit libraries are chaotic; we measure
the realisation scatter of χ² from N seed replicas and include it as the noise term of the GP surrogate. We
scale χ² by κ, measured by matching χ² differences to the per-star likelihood, and marginalise over the
surrogate." Plus a systematic term (user decision, Summary 4).

Why this one:
1. Every number in it is measured: σ_mc from replicas, κ from the per-star likelihood, f from the grid. It has
   the same number of knobs as now (κ replaces T), but each is measured.
2. A global κ needs no dataset weights, so it is consistent with A5 and needs no NNLS re-solve.
3. The library noise is handled where it belongs, so the stated widths do not depend on the 1.5·σ rule.

What it does **not** settle: once the grid is dense, the κ-scaled width is ±2–10% in M_BH (table below),
smaller than known systematics. Neither σ_mc nor κ represents model systematics such as the centre, the M/L
form, or the code version.

### Alternatives considered
| option | verdict |
|---|---|
| **vdB09 convention T = √(2N_obs) = 1263** (van den Bosch & van de Ven 2009, MNRAS 398, 1117: Δχ² = √(2N) as 1σ, used by e.g. WISDOM, NGC 3998 papers). *Verified only through citing papers' descriptions; original not read.* | The most familiar option and a one-line change (`--chi2-temp 1263`). It is a convention, not a measurement: it uses the scatter of χ² over *data* realisations as a parameter width, and N_obs counts 64% floor cells. Its virtue is that it gives a width (×/1.75 converged) of the same size as the known systematics. **One of the two options in the Summary-4 user decision** |
| **Global κ from the exact per-star likelihood** (κ = slope of Δχ²_diag against Δ(−2lnL_exact) over production model pairs) | **Adopted** (part of the recommendation). Calibration against the full likelihood, not the sandwich adjustment |
| **Per-dataset κ_d** (stage0 ratios, or moment-space N_corr) | Amounts to 1/N_corr dataset weighting. It changes the NNLS objective, so a consistent version needs re-solves. That is user decision A5. The current estimates disagree with each other by 5–9× (below) and none is validated |
| **Keep T, but derive it as 1.5·σ_mc** | Wrong in kind: treats noise in f as flatness of L |
| **Lipka & Thomas 2021** (MNRAS 504, 4599; AIC_p = χ² + 2m_eff) / Thomas & Lipka 2022 (arXiv:2206.04067) | Model selection that counts the effective orbit degrees of freedom, which change with θ (n_nonzero 15k vs 18k for 007_001 vs cf01, AUDITOR_C). Relevant to *comparing* χ² across libraries. Not adopted for paper 1. Δm_eff across M_BH has not been measured and could be of the same order as the M_BH Δχ² |

### Calibration numbers on disk, and why none is usable yet
**stage0** (`inference/grid_v2_figs/stage0_baseline.json`; orblib_000_000 = M_BH 100 and 000_001 = 20k from
grid_v2_bench; nll_exact is −2 ln L per `ab_scorecard.py:69–72`). Δ = (100) − (20k), positive means 20k fits better.

| set | Δχ²_diag | Δ(−2lnL_exact) | ratio |
|---|---:|---:|---:|
| HST PM | +13,886 | +2,980 | 4.7 |
| Gaia PM | −2,004 | −63.9 | 31 |
| MUSE | −143 | −2.2 | ~65 (Δexact is noise-sized) |

- **Contaminated.** These "saved" weights are grid_v2_bench solves: dataset weights 8/1/8/4/8, uniform-w
  ridge 1e5, shell rows (`grid_v2_bench/config_bench_v2.yaml:200–240`; the weighted kinchi2 693,825
  reproduces 8·3520 + 505,217 + 8·1455 + 4·35,000 + 8·1101), and ADMM was not converged
  (benchmark_v2_audit). One pair, one direction in θ, one realisation.
- **Moment-space κ** (`ncorr_summary.json`, `measure_ncorr.py`): HST 21.6 (μ) / 41.2 (σ) median,
  Gaia 9.2 / 19.8, MUSE 4.6 / 7.9. It is a ratio of curvatures, tr(I_exact⁻¹ I_diag)/p, with no sandwich J,
  so it is not the magnitude adjustment. It also disagrees with stage0 (HST 4.7) by 5–9×.

---

## σ_mc: what is actually measured

| source | code | runs | Δkinchi2 | per-library σ | applies to basin? |
|---|---|---|---:|---:|---|
| `inv/fix_interp/m00_v3` vs `m00_replica` (orblib_001_001, M 71k, q 0.54, dy ≈ +57k) | turbo v3, production-equivalent (`run_one_v3.py` = config_pooled + turbo_v3 overrides; diff checked) | 2 (seed 4242 vs 4243 with ml·(1+1e-6)) | 2,086.5 | ≈1,475 (one pair: uncertain by a factor of several) | no (far) |
| m06 set (orblib_002_002, M 35.6k, **q 0.24**, dy ≈ +115k) | turbo-era (per AUDITOR_C; code per run not re-verified) | 669,503.1 / 671,626.1 / 672,973.5 / 675,356.7 (+667,635.5 per AUDITOR_C, not re-read) | spread 5.9k (7.7k) | sd 2,454 (2,998 with 5) | no (extreme q) |
| m06 legacy: grid 668,699.4 vs `m06_legacy_rep1` 667,397.1 | legacy | 2 | 1,302 | ≈921 | no |
| `turbo_v4/results/tier3b_eim_summary.json` floor 0 | dithering = 1 (not production) | 2 | 474 | ≈335 | no |
| `run12_v3_summary.json` turbo − legacy | same seed, different integrator | 12 pairs | sd 611 | not a σ_mc estimate: it mixes the code difference with partly correlated realisations, so it bounds σ_mc in neither direction | partly (12 grid models) |
| Dec-7 replicas (ml-reuse-investigation.md:230–242) | DR3-era statistic, χ² ~ 14k scale | 2 pairs | 101 / 227 | ≈124 | **no** (different data and statistic) |
| GP-inferred: 81.7 (N184), 250–380 (audited, floored at 250), 592 (AUDITOR_A M3), "880" (no source; closest is 1302/√2 = 921) | — | — | — | — | not measurements |

Conclusion: in the basin σ_mc is **unmeasured**. Every direct value (921–3,000) is larger than every
GP-inferred value. The noise also looks q- and dy-dependent, so a single homoscedastic σ may not hold.

For scale, the unweighted IMBH contrast from stage0 (M_BH 100 vs 20k at fixed geometry) is
13,886 − 2,004 − 143 + 42 − 92 ≈ 11.7k. The weighted 4,327 of grid_v2_bench is not comparable. Best-in-grid
contrasts are +8.9k (best model with M_BH < 6k) and +6.6k (best > 40k), at different geometries.
σ_mc ≈ 1.5k is therefore about 5–8× smaller than the signal: important for the ranking near the optimum,
not dominant for the overall M_BH contrast.

---

## Check run for this note (node-10, single core, 2.4 min)
- Script: `$W/dr4std/inference/posterior_scale_jobs/posterior_scale_check.py` (read-only).
- Data: N=184 grid, 154 basin models (dy < 50k). sklearn GP, Matern-2.5 ARD, **fixed** white noise σ_mc.
- Method: 400 joint latent draws on 1,947 candidates taken from the saved kin-only T=2000 pocoMC cloud
  (proposal-corrected). Each draw's posterior exp(−f/2κ) is normalised; the draws are then averaged.
  Kinematics only.

| σ_mc | median epistemic sd | κ | M_BH q16 / q50 / q84 | median per-draw ESS |
|---:|---:|---:|---|---:|
| 250 | 2,570 | 1, 5, 40 | 3.3k / 4.6k / 14.5k | 1.0 |
| 600 | 2,266 | 1, 5, 40 | 3.3k / 4.6–4.7k / 14.5k | 1.0 |
| 1500 | 2,436 | 1, 5, 40 | 3.3k / 3.8k / 14.5k | 1.0 |
| 250 / 600 / 1500 | — | 2000 | 3.8k / 10.4–11.2k / 54k (1500: 3.7k / 6.6k / 35.5k) | 25–53 |
| saved Gemini linlog GP, T=2000 | — | — | 6.6k / 16.4k / 36.5k | — |

How to read it:
- Per-draw ESS = 1 means each draw's posterior is a single point. The posterior is therefore the
  distribution of the minimiser of f under surrogate uncertainty. κ is irrelevant anywhere in 1–40.
- σ_mc matters little here because the epistemic sd (~2.3–2.6k) is dominated by sparse coverage
  (154 models in 7D), not by the nugget.
- The q16 of 3.3k sits on the prior floor (log M_BH ≥ 3.5). The best grid model with M_BH < 6k
  (005_004, q 0.28) is +8.9k above the best, and there are no basin models at low M_BH near the 012_002 geometry.
  The draws put their minimum in that unsampled corner. **This is a design limit, not a preference for a low mass.**
- At the same T, my GP and Gemini's GP differ in median by ×1.6 (10.4k vs 16.4k). The choice of surrogate is
  itself a large systematic.
- Limits of this check: σ_mc assumed, not measured; homoscedastic; candidates limited to the support of the old
  T=2000 cloud; GP hyperparameters from ML-II. It is a qualitative check, not a result.

**Converged limit (GP mean only, no draws;** `posterior_scale_jobs/posterior_scale_laplace.py`, node-10, 1.9 min).
- Method: Laplace approximation at the GP-mean minimum (L-BFGS-B in unit space; finite-difference Hessian,
  step 0.01). mscale, rscale and u sit at their bounds and are held fixed; the free dimensions are
  M_BH, q, p and ml.
- Minimum: log M_BH 4.05–4.07 (11.3k–11.7k).
- Caution: the GP mean there is 5.4–5.8k *below* the best model actually run, so the minimum is an
  extrapolation at the parameter bounds.

| κ | sd(log10 M_BH) | M_BH factor (×/) |
|---:|---:|---:|
| 1 | 0.0068–0.0069 | 1.016 |
| 4.7 (stage0 HST ratio) | 0.015 | 1.034 |
| 40 (moment-space N_corr, upper) | 0.043 | 1.10 |
| 1263 (√(2N_obs), vdB09) | 0.24 | 1.75 |
| 2000 (current T) | 0.30 | 2.0 |

Same for σ_mc = 600 and 1500. This is the width the recommended method converges to as the grid is filled.
Only the vdB09 convention or the current T give widths comparable to the known systematics.

---

## (c) What must be measured, and how (prepared, not launched)
All files are in `$W/dr4std/inference/posterior_scale_jobs/`. Run the astronodes precheck (load and free memory) before each launch.

**C1. Basin σ_mc (needed; decides everything).** `replicas_basin.sh` (bash -n checked):
- Uses the existing `inv/fix_interp/run_one_v3.py` (production-equivalent turbo v3).
- Runs: 012_002 (the best model, kinchi2 553,258) at seed 4242 as a reproduction check (config_turbo_v3 also uses admm_tol 1e-10; other overrides are scheduling only) plus 4 seed/ml-perturbed
  replicas; 005_004 (5.5k, q 0.28) ×2; 016_010 (55.8k, dy +6.6k) ×2.
- Cost: 9 runs × ~8 CPU-h, 3 at a time × 24 cores. Read-out: `grep -h '=== DONE' -A1 $W/logs/ps_rep_*.log`.
- σ_mc = sd of the five 012_002 runs (4 dof, ±35%). If the other two models differ by more than 2×, use a
  σ_mc that depends on dy or q.
- Per-dataset split: `dr4std/diagnostics/audit_best_012_002_fitstats.py` (chi2_by_tag) pattern. Not tested on
  replica dirs.
- Caveat: 005_004 is a legacy-code row (iter 5), so its d_kin against the grid includes the code change.

**C2. κ on production weights (required: κ sets the converged width).** `kappa_prod.sh`:
- Runs `ab_proto/ab_scorecard.py` with `config_turbo_v3.yaml` and saved production weights of 6 grid
  models (012_002, 007_001, 013_010, 016_010, 005_004, 004_004), giving 15 pairs across M_BH 3.2k–56k and q 0.28–0.59.
- κ_d = slope of Δχ²_diag,d against Δ(−2lnL_exact,d).
- Cost: ~46 min and ~60 GB per model; node-11/13 only.
- **Untested:** the scorecard imports dynamite-v2. Run one model first and compare its chi2_unw with
  `best_012_002_fitstats.json` chi2_by_tag.

**C3. Code change (small; for the main session).** In `active_gp_inference.py` (v1):
1. Replace the learned noise (:380) with a fixed noise σ_mc taken from C1.
2. Fit the GP in the basin unwarped, or keep log1p and map σ_mc through the warp derivative per point.
3. Replace the single-cloud reweighting (:686–700) by per-draw weights at T = 1 on a candidate set
   (feasible Sobol points + training points + the T=2000 cloud), as in `posterior_scale_check.py`.
4. Replace the stop gate epi/T (:1332) by: median per-draw ESS ≫ 1 (the surrogate no longer limits the width).
5. Leave T only in :514/:1079/:1402 (design).
6. Delete the logZ outputs, or label them as not Bayes factors.

**C4. Grid gap (user decision).** The posterior's low-M_BH side sits where there are no basin models. BAPE run at
T = 1 targets exactly that region. About 12–24 models at M_BH 3–10k around the 012_002 geometry
(~8 CPU-h each) would be needed before quoting a lower tail.

**C5.** After C1 (and C3), re-run `posterior_scale_check.py` with the measured σ_mc
(`cd $W/dr4std/inference/posterior_scale_jobs && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python posterior_scale_check.py`, edit the σ list).

Prerequisites that matter more once T is gone:
- The LVM shot-noise error fix. LVM χ²/pt is 13–16 now, and its Δχ² enter f at full weight instead of ÷4000.
- The chi2_ext `+=` check for the legacy rows (priority B2).

---

## (d) How the M_BH numbers change (qualitative)
| quantity now | basis | after the change |
|---|---|---|
| kin-only 16.4k (6.6–36.5k) | T = 2000 | **Now:** unresolved below about 10–15k because of grid coverage (the crude check gives 3.3k / 4.6k / 14.5k, but both tails come from extrapolation into the unsampled low-mass corner). Neither a detection nor a limit is established until C4. Gemini's LOCAL_AUDIT (18% of mass at 3.16–5k) is corroboration only. **Converged:** GP-mean minimum ~11.5k, width ×/1.02–1.10 for κ = 1–40 |
| T-reweighted kin-only: T600 16.4k (10.6–23.1k), T1263 17.4k (8.3–32.5k), T4000 14.6k (5.6–39.7k) | audited summary | On the current grid the width is surrogate-limited, not √κ. On a dense grid it becomes √κ-scaled and narrow (±2–10%), so a systematic term becomes necessary |
| hard-escape 24.2k (15.1–43.0k), soft-escape NW 31.4k (21.2–50.8k) | escape term vs dy/2T | The soft escape term loses its leverage, because the kinematic contrast per draw grows by T/κ = 2000. Fast stars act essentially as a hard lower bound. The median will move toward the escape-allowed lower edge, but how far is **not computed** (C3 + C5 with escape on) |
| centre choice moves M_BH ~50% | escape term | Probably smaller, because the soft term matters less. Not computed |
| logZ, Bayes factors | ÷T | Void. Do not quote |

All current M_BH numbers depend on T and on the surrogate (×1.6 between two GPs at equal T). None can be quoted as calibrated until C1–C3 are done.
- **Now:** the error budget is dominated by grid coverage and library noise.
- **After C4:** it is dominated by whatever systematic term the user chooses to state.

---

## What I did not establish
- σ_mc in the basin (the core unknown); whether noise is homoscedastic; which dataset carries it.
- κ on production weights; whether κ_d differ across datasets beyond the noise.
- Whether ab_scorecard runs on turbo-v3 production outputs.
- The escape-on posterior under the new scale.
- Whether Δm_eff (Lipka & Thomas) varies with M_BH enough to bias Δχ².
- Original text of van den Bosch & van de Ven 2009 (checked only through citing papers). The composite-likelihood
  and Baker et al. citations were verified only at abstract/listing level.
