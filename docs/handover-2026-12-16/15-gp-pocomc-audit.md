# 15 — Audit of the GP / BAPE / escape-prior / pocoMC inference layer (2026-12-17)

Owner: this file only. Not committed. Read-only on repos and node; scratch scripts and outputs in
node `$W/tmp/gp_audit/` (`$W` = /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat).
Builds on 09-posterior-scale.md (T = 2000 hand-set; κ / σ_mc replacement), 08-grid-integrity.md, 12-launch-plan.md
(σ_mc at the optimum ≈ 167 per model from rerun_top seed 4243). Sign convention below: z = (true − predicted)/sd.

## Verdict and recommended pipeline (one paragraph)

The inference layer is mostly correct code wrapped around three choices that drive the answer: the hand-set T,
the hard escape cut during steering, and a surrogate that is still the main source of uncertainty near the
optimum. **The hard escape cut, not T, is the main steering bias.** v1 production ran
`--escape-mode auto` → hard (P_bound ≥ Φ(−2)), and that cut removes **100 % of the prior volume below
M_BH = 10k** and 31 % of 10–18k at every geometry (measured below). Every BAPE, Sobol and pocoMC candidate passes
through it, so not one of the 132 turbo-era models (iters 6–16) lies below 10k. The 16 models in 3.2–10k are all
legacy-code rows (iters 0–5), and the best of them is +8.9k above the minimum. Every "kinematics-only" lower tail
quoted so far is therefore extrapolation from 16 old-code models. With the escape term on, this matters less:
the soft term itself is −100 nats (median) at 5.6–10k and −330 at 3.2–5.6k, so it excludes that region about as
firmly as the cut did. The gap therefore undermines every kinematics-only statement, and every test of whether
kinematics and the fast stars agree, more than it undermines the escape-on headline. pocoMC is **not needed**: plain Sobol
importance sampling of the same GP mean reproduces the audited kin-only pocoMC M_BH quantiles to ≤ 1 %, in seconds
on one core. The adopted linlog GP is calibrated-to-conservative on leave-one-out in the basin. Its basin
prediction error (RMSE 1.2–1.7k) is still 7–10× the measured library noise (σ_mc ≈ 167), so the posterior is
surrogate-limited, as 09 found.

**Recommended pipeline for paper 1** (the simplest defensible one):
1. Fill the low-mass gap with an explicit design that ignores escape: the prepared `dr4std/lowmbh` batches
   A (1D M_BH slices at the two best geometries) and B (Sobol in the top-10 box with log M_BH ∈ [3.5, 4.0]).
   Do not use BAPE for this.
2. Fit one GP: Matérn-5/2 ARD, unwarped on dy < 50k, noise **fixed** at the measured σ_mc. Turbo rows only, unless
   the overnight result clears the legacy rows.
3. Use ln L = −χ²/(2κ) with κ measured (C2), plus the soft fast-star term ln P_bound (not divided by κ), with the
   tidal zero-point as a stated choice.
4. Compute the posterior as per-draw-normalised weights averaged over joint GP draws, on a defensive-mixture
   candidate set (`posterior_kappa.py`; one open issue below). No pocoMC, no logZ, no BAPE in the
   reported posterior.
5. Validate by (a) LOO coverage on the grid and (b) blind predictions for the lowmbh points, saved before they run.
   Report "surrogate-limited" whenever the median per-draw ESS ≈ 1.

## Component classification

| component | file:line (v1 = node `active_gp_inference.py` pre-20261217 b5ffd9e7; v2 = `active_gp_inference_v2.py`) | class |
|---|---|---|
| Matérn-5/2 ARD on the unit cube, Standardize outcome | v1 :356–396, v2 :540–630 | SOUND |
| v1 GP: log1p(dy/2000), learned noise, **no hyperpriors** (custom `covar_module`/`likelihood` drop BoTorch defaults) | v1 :380–384 | DROP (biased at the basin floor; see F2) |
| v2 linlog (linear to 30k, log above), Gamma priors, noise floor 250 | v2 :491–537, :582–605 | SOUND for diagnostics; the floor does not bind |
| v2 linear_basin + wall GP | v2 :548–565, :704–716 | FIX or DROP: the wall guard is applied only in `predict_dy`. pocoMC (:904 `predict_warped`+`inv`) and `sample_joint_dy` ignore it, and `log_r` (:940) subtracts a guarded mean from unguarded draws. The adopted linlog run is not affected |
| analytic LOO | v1 :398–453 (omits ConstantMean, ddof 0), v2 :631–690 (fixed) | v1 FIX (done in v2); v2 SOUND (refit-LOO agrees, below) |
| BAPE score: 15-pt Gauss–Hermite SD of exp(−dy/2T) | v1 :496–519 | SOUND as code. The target depends on T |
| Kriging-believer batch: rank-1 Schur downdate of the posterior variance, fixed mean | v1 :521–610 | SOUND (exact downdate for a noisy fantasised observation) |
| candidate pool 50 % T + 30 % 2T pocoMC samples + 20 % Sobol, all filtered by feasibility (including the escape cut) | v1 :1188–1208, :1402–1416 | FIX: this is the path by which the hard cut steered the grid |
| stop gate (epi/T ≤ 0.4 **or** epi/noise ≤ 0.4, shift, ΔlogZ, streak 2) | v1 :1331–1339 | DROP: it never fired (converged_streak = 0 in all 8 rounds); the grid stopped on the model budget |
| escape term: P_bound = Π Φ((v_esc − v)/σ), star in the sky plane (upper bound on P), 3D quadrature where vlos is known | `dynamite_analysis/escape_feasibility.py` (md5 0c3afb14) :94–125, :244–315 | SOUND as a likelihood **if** all fast stars are assumed bound (state this) |
| hard mode (cut at Φ(−2)) | v1 :280–282, default `auto→hard` :168–169 | DROP |
| soft (prior) mode, not divided by T | v1 :283–284 | SOUND form. Its relative weight was arbitrary while T was arbitrary |
| tidal zero-point Φ(r_t = 2800″) = −G M_tot / r_t | v2 :111–230; `run_final_audited_posteriors.py` :67–114 | SOUND physics, minor effect (marg median 32.9k vs 34.2k without); the 2800″ source is not cited in code (Harris gives about 48′; not verified) |
| pocoMC 1.2.6 on the GP mean | v1 :619–660 | DROP (equivalent to QMC; F4) |
| epistemic reweighting of one pocoMC cloud by 64–128 joint draws | v1 :680–702 | DROP: the support is truncated to the mean-GP cloud. Replace with per-draw weights on a candidate set |
| logZ, logZ_abs, logZ_marg | v1 :657–660, :740–746 | DROP: they scale with 1/T and are not Bayes factors |
| Phase-4 verification: 24 models, farthest-point stratified, IS-ESS | v1 :1094–1148, :1494–1560 | the OOS check is useful; the IS-ESS is not an unbiased statistic (v2 adds IID mode). Keep as "held-out RMSE / z", drop the ESS |
| effective prior | v1 :222–224, :263–285 | log-uniform in M_BH (10^3.5–10^5), f_M and f_r (×/2); uniform in q (0.2–0.75), p (0.9–0.999), u (0.95–0.9999) and Υ (2.4–3.4); truncated by q ≤ p ≤ u and DYNAMITE `validate_parset` (and, in v1, the escape cut). This matches the DYNAMITE box. The paper (`oCen_Dynamite_Paper_I/sample701.tex:352`) refers to `tab:parameters` for the prior ranges, but that table/label does not exist, so the paper currently states no prior forms. SOUND, but write it down; the M_BH floor at 3.2k makes any lower limit prior-bound |
| synthetic benchmark | v1 :962–1050 | UNREPRESENTATIVE (F6) |
| `_temp_reweight_summary` (T ∈ 600…4000 from one T=2000 cloud) | `run_final_audited_posteriors.py` :178–200 | correct algebra, weak support at low T (ESS 214/4421 at T600) |

## Findings, ranked by severity

### F1 (critical for any kinematics-only or tension claim; moderate for the escape-on headline): the hard escape cut made M_BH < 10k infeasible during steering
- v1 `from_dynamite_config` resolves `--escape-mode auto` to `hard` (v1 :168–169), and
  `run_dr4grid_inference.sh:54` passes `--escape-mode auto`. The N=184 `inference_summary.json` records
  `escape_mode: hard`. `feasibility_and_log_prior_extra` (v1 :263–285) sets infeasible every point with
  log P_bound < log Φ(−2) = −3.783. It runs on the Phase-1 Sobol pool, the BAPE pool (:1206) and inside the pocoMC
  likelihood (:636).
- **Measured** (`$W/tmp/gp_audit/esc_cut_audit.py`; v1 adapter on `config_turbo_v3.yaml`, 6,201 feasible Sobol points; json alongside):

  | M_BH bin | pass fraction (all) | pass fraction (ml 2.8–3.0, q 0.35–0.55) |
  |---|---:|---:|
  | 3.2–5.6k | 0.00 | 0.00 (n=67) |
  | 5.6–10k | 0.00 | 0.00 (n=81) |
  | 10–17.8k | 0.69 | 0.69 |
  | ≥ 17.8k | 1.00 | 1.00 |
- **Placement** (`gp_loo_audit.json` → placement): iters 6–16 (132 turbo models: BAPE rounds and Phase-4) hold
  **0** models below 10k. All 16 models in 3.2–10k are iters 0–5 (legacy code). Basin coverage by mass bin:
  3.2–6k: 11 models, best dy +8.9k; 6–10k: 5 models, best +14.2k; 10–15k: 69 models (37 with dy < 10k); 15–25k: 49.
- log P_bound under the same adapter (`followup.json`; median / max per bin): 3.2–5.6k −333 / −96;
  5.6–10k −100 / −3.9; 10–17.8k −1.8 / −0.3; ≥ 17.8k ≈ 0. The soft term is therefore effectively a cut below about
  6k, and strong (tens to hundreds of nats) in 6–10k.
- So the low-mass corner that dominates every kinematics-only lower tail (09 §check; the audited kin-only
  6.6k/16.4k/36.5k; my QMC: 30 % of the T=2000 mass below 10k) rests on extrapolation from 16 old-code models.
  That hole was made by the acquisition, not by the data.
- Code-version caveat: I evaluated today's `escape_feasibility.py`/`escape.py`. Both carry uncommitted edits with mtime
  2026-12-14 14:26 UTC (imbh_offset support; exact 3D quadrature replacing the linearised 3D speed). The N=184 run
  started about Dec 14 12:40 UTC (wall 101,554 s, ending Dec 15 16:56 local), so it loaded an earlier working-tree
  version that I cannot reconstruct. The config fast-star table (Nov 13) and `config_turbo_v3.yaml` (Dec 13 20:53)
  predate the run. The placement data do not depend on the code version: no turbo-era model lies below 10k, and the v1
  posterior q16 stayed at 12.8–14.5k in every round.
- Fix: in the reported posterior, the escape term is soft (or off for kin-only). For design, never filter candidates
  by it. The prepared `lowmbh` A/B batches do neither, which is correct.

### F2 (high, surrogate): the steering GP (v1 log1p, no hyperpriors) is biased high at the basin floor; noise collapse
- Recomputed from the 184-model table (`gp_loo_audit.py`, analytic LOO including noise, ConstantMean included):

  | GP | b5k (n=28) in68 / in95 / z̄ / z sd | b10k (n=82) in68 / in95 | all (n=184) in68 / in95 | best model LOO pred (truth 0) | basin RMSE dy<5k / <10k |
  |---|---|---|---|---|---|
  | v1 log1p, no priors (production steering) | 0.54 / 0.86 / −0.84 / 1.13 | 0.65 / 0.95 | 0.74 / 0.96 | **+2,808 ± 964** | 1,199 / 1,789 |
  | v2 linlog (adopted audited GP) | 0.71 / 1.00 / −0.33 / 0.75 | 0.72 / 0.96 | 0.75 / 0.96 | −7 ± 1,596 | 1,233 / 1,704 |
  | v2 linlog, noise floor 0 | identical (floor does not bind) | | | | |
  | linear on dy<50k, noise **fixed 167** | 0.79 / 1.00 / −0.31 / 0.74 | 0.72 / 0.99 | 0.70 / 0.94 (n=154) | +709 ± 1,905 | 1,414 / 1,822 |
  | linear on dy<50k, noise fixed 400 | 0.82 / 1.00 / −0.34 / 0.68 | 0.77 / 0.99 | 0.74 / 0.95 | +938 ± 1,891 | 1,390 / 1,808 |
  | v2 linlog, **refit-LOO** (hyperparameters re-optimised per fold), b5k | 0.75 / 1.00 / −0.35 / 0.77 (n=28) | | | | |
- Reading:
  - v1 over-predicts dy at the best models: it under-covers at b5k and puts the best model at +2.8k. It was the GP
    that chose every BAPE batch.
  - The adopted linlog GP is calibrated-to-conservative, and its analytic LOO is not optimistic (refit-LOO agrees).
  - With noise fixed, the marginal likelihood is higher at σ = 167 than at 400 (MLL 2.72 vs 1.85; only these two
    values tried, not profiled). This is consistent with σ_mc of at most a few hundred, so a fixed σ_mc = 167 does not
    fight the data. The learned linlog noise (370) is noise plus lack of fit.
- Noise collapse in v1 (convergence_history): learned noise at dy=1k fell from about 1,200 to 38 at round 4
  (N=124) and stayed at 35–82 (82 at N=184). Under log1p, a constant g-noise means χ² noise of σ_g (2000 + dy): about 55 at
  the optimum (3× below the measured 167), but about 1.6k at dy = 57k and 3.2k at dy = 115k. Those far-field
  values happen to match the off-optimum replica values in 09 (1.5k, 2.5–3k). So the log1p shape of the noise is
  plausible; the ML-II level at the optimum is too low and non-identified (nugget vs lengthscale, no priors).
- Lengthscales (unit cube, linlog): ml 0.35, q 0.52, m-bh 0.72 (≈1.1 dex), u 0.93, p 1.35, mscale 1.46,
  rscale 1.97. mscale, rscale and p are almost unconstrained by the 184 models.
- Out-of-sample (24 Phase-4 models, Gemini): z_g sd 0.59 (v1), 0.50–0.72 (audited refits) → held-out intervals
  are 1.4–2× too wide (conservative). RMSE 2.9–3.6k. These 24 were farthest-point picks inside the escape-feasible
  T=2000 cloud, so none tests the low-mass region.

### F3 (high, framing): T did not decide much, and the stop rule decided nothing
- BAPE at T=2000 spreads models over the dy ≲ 20k shell (median dy per BAPE round 4.8k–18k; `placement`).
  That is a reasonable surrogate-building design, broader than any κ-posterior. T did set the escape-vs-kinematics
  balance in the soft mode and all reported widths (09).
- Stop gate: `converged_streak` = 0 in every round (epi/T 1.46–3.33; epi/noise 2.4–175). The run ended at
  `max_models` (160 + 12 > 168) and then ran 24 verification models. The paper should say "fixed budget";
  the gate machinery can go.

### F4 (medium, simplicity): pocoMC is equivalent to direct quadrature over the GP
- Same linlog GP, same prior box, q ≤ p ≤ u, kin-only, T=2000 (`qmc_is_linlog_kinonly`): 2^17 scrambled Sobol →
  99,220 feasible points, self-normalised weights exp(−dy/2T). M_BH q16/q50/q84 = **6.53k / 16.53k / 36.09k**
  (ESS 515), vs the audited pocoMC `kin_only_T2000` mean-GP quantiles **6.57k / 16.42k / 36.45k**. Agreement ≤ 1 %.
  (My refit GP may differ slightly from Gemini's; the triaxial `validate_parset` check beyond q ≤ p ≤ u was omitted.)
- Uniform QMC fails at small κ: ESS = 107 (T 1263), 14 (T 600), 1.2 (T 100), 1 (T ≤ 10). There the GP-mean
  posterior collapses onto one point. The right tool is a defensive mixture with per-draw weights
  (`posterior_kappa.py`), not pocoMC; pocoMC at small κ would only locate the GP-mean minimum.
- What pocoMC brought: a pocomc + zuko overlay, seed dependence (Gemini reports ±20 % in M_BH at n_eff = 256), a
  logZ that is void under tempering, and an epistemic step that can only reweight its own cloud. Diagnostics used:
  logZ error only. No ESS or seed-stability gate in v1. **DROP.**

### F5 (medium, prior terms): escape term sound as a likelihood, hard cut not; tidal zero-point minor
- `log_p_bound` / `_log_p_torch_from_vesc`: per-star Gaussian errors; the sky-plane geometry gives an upper bound on P
  (favours low mass, conservative for an IMBH claim). vlos stars use exact 1D quadrature. Mass handling assumes
  `reuse_orblib_across_ml: false`, which holds in `config_turbo_v3.yaml:208`. Correct.
- The assumption that must be stated: every fast star is a bound member. The noK variant tests one star (median
  34.8k vs 32.9k).
- The distance rescale (v2d and v2d_err × 5.494/5.43; vlos unscaled) is correct for proper motions.
- Steering vs reporting used different star tables: the v1 production steering used the config's Häberle+24 table;
  the audited suite used Goold+26. Under the hard cut this changes which masses were ever proposed.
- IMBH offset: the escape term puts the Plummer at (−0.37″, 0.41″) while the kinematics are centred. This is a
  documented inconsistency; the centre choice moves the median by about 50 % (09).
- Double counting with kinchi2: UNCLEAR, probably negligible. The HST PM histograms (`hst_veldist_pm_2dhist.npz`, 23×23
  cells, `vxrange = vyrange = 82.8`; I did not verify whether that is a half-width in km/s) are built from per-star
  cell assignments of about 611k stars. If the fast stars are in that sample and inside the range, they also enter
  kinchi2 as tail counts. Their χ² leverage is tiny next to the explicit term, but the same data are used twice.
  Test: match the fast-star positions to `PM_star_aperture`/`PM_star_cell` (needs the star IDs; not done).
- Hard vs soft vs tidal (audited, T=2000, marg q50): hard-notidal 27.8k, soft-notidal 34.2k, soft-tidal 32.9k.
  Under κ ≪ T the kinematic contrast grows by T/κ and the soft term loses leverage (09).

### F6 (medium, validation): synth_val is not representative
- What it was: v1 `--synthetic-benchmark`, T = 1500, injected σ = 880 homoscedastic, one seed, escape off,
  168 models. Truth = the minimum of a smooth quadratic + quartic surface placed inside the box (log M 4.10).
  Result: every parameter is within about 1σ of the truth (M_BH 12.7k [7.6k, 20.9k] vs 12.6k). OOS z sd 0.84,
  IS-ESS 88 %.
- Why it does not validate the DR4 inference:
  - one realisation (no coverage);
  - the curvatures were tuned so that the T=1500 width is about 0.2 dex, so the check is circular;
  - a convex, stationary surface, while the real surface is non-stationary with its optimum at the u and mscale
    bounds;
  - no escape cut, so the F1 mechanism cannot appear;
  - the stop gate never fired there either (streak 0 in all rounds).
- The log1p homoscedastic g-noise did not recover the injected noise: learned 497 at dy = 1k, i.e. about 330 at
  dy = 0 and about 2k at dy = 10k, against a constant 880.
- Also: the real GP-mean minimum sits at prior bounds (09 Laplace: mscale, rscale, u; my QMC minimum at
  u ≈ 0.9993, mscale unit ≈ 0.92). Any M_BH result is conditional on the edges of the box.

### F7 (low): smaller code issues (none affect the adopted numbers)
- v1 BAPE candidates: `min_unit_dist` 0.025 in 7D is weak diversity, but KB variance downdates dominate. Fine.
- v1 :1525 clamps the verification dy at 0 (v2 fixed). v1 :684 used `replace=False` resampling (v2 fixed).
- `run_final_audited_posteriors.py` is repo-only. It imports `active_gp_inference` from its own directory, which is v2 under the v1 name (md5 bb1e07be).
- The prior box lower edge is log M = 3.5. The no-IMBH comparison point (100 M☉) is outside the prior, so a lower
  limit cannot be claimed and M_BH = 0 is not a model in the posterior (user decision whether to extend the box).

## Review of posterior_kappa.py (other agent; read, not edited; md5 0a71c0f8)
Design matches the recommendation: fixed σ_mc, unwarped basin GP, per-draw normalised weights, a defensive
mixture with exact q density, extrapolation flags, Laplace limit, no pocoMC. Points to check:
1. **GP-mean posterior in `smoke_s200` does not match the GP-mean minimum** (partly checked). z0 (L-BFGS) is at
   log M 4.136 with mscale and u at their upper bounds, dy −5,196 below the best model. I confirmed it is the
   global minimum of the same fixed-noise GP (σ 200, dy < 50k, all 184 rows): 2^17 Sobol points give an interior
   minimum of only +705 (log M 4.43), and 20 L-BFGS starts from the lowest Sobol points all return z0. It is
   feasible (`validate_parset` included) and inside the wall (wall-GP dy −3.1k; `followup.json`, `z0check.py`).
   Yet the GP-mean posterior at κ = 1 and 4.7 sits at 38.3–39.9k, with `capped: true` (3,000 of the kept
   candidates, random) and GP-mean ESS = 1. At small κ the two must coincide, so the candidate set or the weighting
   misses z0. Possible causes, not resolved: the random cap, too few box draws in the clipped corner box, or the
   steep corner extrapolation. Debug step: print min(mu) and its θ over the candidates before and after the cap. Until
   then, the κ ≤ 4.7 rows cannot be quoted. Note also that z0 is itself an extrapolation into a prior corner. The
   flags show it: at κ = 1, 68 % of the mass is within 2 % of the u bound and 50 % at the mscale bound.
2. `--min-iter` defaults to 0: the 52 legacy rows enter the GP with no code-offset term. Make the choice explicit (6 = turbo only) until the overnight result decides.
3. `load_rows` de-duplicates identical parameters by keeping the first row. Replicas should be kept (fixed noise
   handles them) or averaged with σ/√n.
4. κ slope: noise in both axes attenuates it slightly; with 6 models spanning tens of thousands in χ² this is
   negligible. LVM has no exact term, so κ is fitted without LVM but applied to a kinchi2 that includes it.
5. Homoscedastic fixed σ_mc out to dy = 50k under-states the far-field noise (1.5–3k measured). LOO above shows this is harmless for calibration; use a dy-dependent σ if C1 shows a trend.

## Minimal tests (prepared, not launched)
All are in `$W/tmp/gp_audit/`, single core, no DYNAMITE runs, read-only on grid/repos (they load
`config_turbo_v3.yaml` with `reset_existing_output=False`, as `run_final_audited_posteriors.py` does). The config
reader printed a diff against a stored config (legacy_fortran directory). Checked afterwards:
`find $W/dr4std/grid -maxdepth 2 -newermt '2026-12-17 01:20'` returns nothing, so nothing under the grid was
written. `followup.py` → `followup.json` holds the log P_bound bins and the z0 global-minimum check.

| test | script → output | footprint | decides | status |
|---|---|---|---|---|
| LOO coverage: 5 GP variants + refit-LOO (b5k) + placement table + QMC-vs-pocoMC | `gp_loo_audit.py` → `gp_loo_audit.json` | 1 core, 83 s, < 2 GB | F2, F3, F4 | ran |
| escape hard-cut volume by M_BH | `esc_cut_audit.py` → `esc_cut_audit.json` | 1 core, 21 s | F1 | ran |
| **blind predictions for the 24 lowmbh A/B points** (linlog and fixed-167 GPs; dy, sd_lat, sd_tot), saved before they run | `preregister_lowmbh.py` → `preregister_lowmbh.json` (records the md5 of `run_lowmbh.py`) | 1 core, 30 s | the only real out-of-sample test in the extrapolated region | ran (predictions frozen) |
| (provenance) | `preregister_lowmbh.json` md5 f81b07e926b78b461d8420e27f1b031c, written 2026-12-17 01:43:23 UTC, before any lowmbh run | | | |
| score the predictions when lowmbh finishes | z = (kinchi2_obs − y_min − dy_pred)/sd_tot per point; coverage at 68/95 %; the same for both GPs | seconds | is the GP trustworthy below 10k? | after lowmbh |
| posterior_kappa: turbo-only vs all rows | `posterior_kappa.py --min-iter 6` vs `--min-iter 0`, both with the lowmbh tables, `--sigma-mc 167`, with `n_cand_max` raised or the boxes kept | 4 cores, minutes | legacy-row influence on the posterior | after the cap fix |
| z0 feasibility in posterior_kappa | `z0check.py` | 1 core, 24 s | posterior_kappa item 1 | ran |

Blind predictions (dy above the grid minimum, linlog GP, ± total sd): at the 012_002 geometry
M = 10k / 7.9k / 6.3k / 5.0k / 4.0k / 3.2k → +0.7k / +2.2k / +4.3k / +6.9k / +10.1k / +13.6k (sd 1.6k → 9.2k). At
007_001: +0.4k / −0.1k / +0.2k / +1.3k / +3.1k / +5.6k (sd 0.9k → 7.7k). B Sobol points +3.2k to +31.9k. The
fixed-167 GP agrees within its sd. So the GP itself cannot tell whether M_BH ≈ 6–8k at the 007_001 geometry is
as good as the best model. That is exactly what batch A decides.

## What I did not check
- The exact escape-feasibility code the N=184 run loaded (working tree edited after the run started; see F1).
- Whether the fast stars are inside the HST histogram sample (F5).
- The DYNAMITE `validate_parset` constraint in the QMC check (only q ≤ p ≤ u was applied).
- pocoMC seed stability myself (Gemini's ±20 % at n_eff = 256 is quoted, not reproduced).
- Gemini's reported escape anomaly (2.75 % of hard-mode samples below log_p_propose) was not reproduced.
- The source of r_t = 2800″.
- Anything in grid v2 (8-D, alpha-seg).
