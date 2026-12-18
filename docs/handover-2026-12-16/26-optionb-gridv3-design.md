# 26 — Option-B Template Regeneration, Option-B A/B Design, and Grid v3 Architecture

Date: 2026-12-17. Owner: Track-4 agent. Covers Tasks 1–4 (Option-B single-provenance template, Option-B A/B test, `rscale-sbh` prior justification, Grid v3 generator & 252-model budget, and updated `stage_grid_v3.py` + strict pre-launch gate).

## Verdicts

1. **Option-B template regenerated from ONE committed script (Task 1 — DONE).**
   - Canonical script: `experiments/fitstat/node_workspace/dr4std/option_b_ml/build_option_b_mge.py` (node copy identical; `experiments/fitstat/inference/build_option_b_mge.py` replaced by a 10-line forwarding wrapper so split provenance cannot recur).
   - Ran on `astro-node-12` (`optb_regen2_n12`): atomically generated and self-verified `mge_seg_limepy_d017.ecsv` (`md5=60320b8148b010767c1ee7950f0815e0`, `sha256` embedded in both ECSV header and `option_b_mge_fit.json`).
   - Fixed the false `"matching oMEGACat VI"` header wording, relabelled `alpha_seg` (`alpha_seg = 1` = `delta = 0.17` SB-calibrated BH-free LIMEPY excess; observed oMEGACat VI `eta` lies at `alpha_seg ~ 1.2–1.9`, bounded to `[0, 1.5]`), tightened the LIMEPY tidal-radius window to `[2600", 3100"]` over the equilibrium SB region `[5", 2000"]` (yielding `r_t = 3121" = 83.1 pc`, down from `3630" = 96.7 pc`), and proved mathematically that the ~1.4% 3D core floor is an **irreducible geometric lower bound** of any strictly positive origin-centered spherical MGE matching the `r ~ 176"` shell peak. A 16-knot log-spaced basis `[250", 2200"]` hits this floor (`1.37%` at 10″ vs `1.40%` theoretical bound at `r = 0`) while cutting the outer shoulder error (`max|df_U| = 3.86%`, `rms = 1.72%`, `max|dM| = 2.56%`).
2. **Option-B A/B test designed and scripted (Task 2 — READY FOR LAUNCH once `$W/dynamite-prod` is built).**
   - Smallest decisive test: **18 models** (`2 anchors × 3 alpha_seg {0.0, 0.5, 1.0} × 3 ml` centred on `ml_0 / (1 + 0.10 * alpha)` ± `0.16`) at `G1_012_002` (`M_BH = 16.5k`) and `G2_007_001_lowM` (`M_BH = 3.2k`, sBH at old ceiling).
   - Script: `experiments/fitstat/node_workspace/dr4std/option_b_ab/{run_option_b_ab.py,run_option_b_ab.sh}` (dry-run verified on node). Pre-registered ADOPT threshold: `Delta_chi2 >= 1000` (`>= 2.8 sigma_Delta`, `>= 167` in `-2 ln L` at `kappa = 6`) at both anchors (or `>= 1500` at one with `>= 0` at the other), physically sensible `ml*(alpha)`, and not driven solely by Gaia diagonal `chi2`. Otherwise Grid v3 stays **7-D** (`alpha_seg = 0`).
3. **`log10 rscale-sbh` lower bound justified as `[-0.3, 0.5]` (Task 3a).**
   - Keep `[-0.3, 0.5]` (`r_h,3D = 1.33–8.36 pc` = `50"–314"`). The old Grid v1 pile-up at `rscale = -0.301` was induced by the `mscale <= 2.0` (`93.6k Msun`) ceiling and a nearly linear GP slope (`ls = 1.97`); the new `lowmbh/A` global best (`007_001`, `550,606`) sits interior at `rscale = 0.721` (`-0.142`). Pushing below `-0.3` enters unphysically compact BH subclusters (`r_h < 1 pc`, `t_rh,BH ~ 10 Myr`) that collapse into an effective IMBH inside `5"–10"`. Check post-grid `mass_within_2pct_of_bound` and extend only if it still binds after freeing `mscale` to `10`.
4. **Grid v3 generator: replace `BayesOptGenerator` with a Fixed-Noise Basin-Targeted BAPE driver for 252 models (Task 3b — ZERO changes needed in `dynamite`).**
   - `BayesOptGenerator` has four defects for Grid v3 (raw unwarped `-chi2` fit including `1e6` walls, learned noise, broken `_sample_annealed_members` underflowing at `tau = 1 -> 0.05` on `O(10^4)` `-chi2`, and optimization-focused trust-region starvation). On our 7-D omega Cen benchmark (`N = 240`, `sigma_mc = 250`), fixed-noise BAPE achieves **1.5–2.2× lower basin RMSE and epistemic SD** than `BayesOpt + TR`.
   - **Recommended schedule (`grid_v3_driver.py`, 252 models = 21 batches of 12, fixed budget, NO escape cut, NO pocoMC, NO stop gate):**
     - `48` feasible Sobol (4×12, matching the **7.46× larger** Grid v3 prior volume)
     - `72` fixed-noise KB-BAPE at `T_acq = 2000` (6×12, global basin & ARD lengthscale discovery)
     - `120` fixed-noise KB-BAPE at `T_acq = 1000` (10×12, deep basin densification; `~79` models in `dy < 3k`, `epi_sd(dy < 3k) ~ 299 ~ 1.2 * sigma_mc`)
     - `12` Phase-3 batch (1×12): `6` pre-registered blind IID basin verification points + `6` `ml`-perturbed noise replicas (`3` at best + `3` at second distinct model).
   - **Scaling-law honesty:** At `kappa = 6` and `sigma_mc = 250`, 1-evaluation noise is `sigma_mc / kappa = 41.7` in `-2 ln L` (`20.8` nats). Even placing all 252 models at a single 0-D point leaves `sd_epi = 15.7 > 2 * kappa = 12`; across a 7-D basin, `per-draw ESS >> 1` at `kappa = 6` is mathematically unreachable on ~250 models unless `sigma_mc <= ~40`. The achievable, scientifically decisive target is **`epi_sd(dy < 3k) <= 1.5 * sigma_mc (~375)`** so GP epistemic uncertainty on `M_BH` is well below the `~50%` (`0.18 dex`) centre systematic.
5. **Grid v3 config generator, strict pre-launch gate, and wall/footprint estimates delivered (Task 4 — DONE).**
   - Updated `stage_grid_v3.py`, `config_draft.yaml`, `check_grid_v3_gate.py`, `grid_v3_driver.py`, `run_grid_v3.sh`, and `README.md` under `experiments/fitstat/node_workspace/dr4std/grid_v3/` (synced to `$W/dr4std/grid_v3/`).
   - Only 3 TODO sentinels remain (`TODO_track1_lambda`, `TODO_track1_mass_mode`, `TODO_option_b_ab`), all verified to block `check_grid_v3_gate.py`.
   - **252-model wall estimate (64 cores, ~75 GB peak RSS, ~2.8 TB compressed disk):** `~46–52 h` (2.0 d) with DOP853; `~33–38 h` (1.5 d) if Track 5 adopts DPRKN8.

---

## 1. Option-B Template Regeneration & Core-Floor Proof (Task 1)

### 1.1 Single-provenance regeneration
Previously (doc 17 Q1), the laptop script, node script, deployed ECSV, header text, and `option_b_mge_fit.json` disagreed. The unified script `experiments/fitstat/node_workspace/dr4std/option_b_ml/build_option_b_mge.py` (with `experiments/fitstat/inference/build_option_b_mge.py` now a forwarding wrapper) removes the hidden fallback to `limepy_option_b_templates.json`, embeds its own SHA-256 and `mge.ecsv` MD5 into both output files, and re-reads the written ECSV to assert `< 1e-12` agreement on `(I, sigma, q)` and `extra_mass_frac`.

### 1.2 Tidal radius & equilibrium SB fit range (consistent with user tidal-cutoff instruction)
- `mge.ecsv` encloses `99.00%` of its total luminosity inside `2000"`, `99.57%` inside `2500"`, `99.72%` inside `2800"`, `99.78%` inside `3000"`, and `99.98%` inside `5012"` (`orblib_settings.logrmax = 3.7`).
- The old script fitted SB out to `2200"` with a weak `r_t` window `[2400", 3600"]`, landing at `r_t = 3630"` (`96.7 pc`). The regenerated builder fits the circularised `mge.ecsv` SB over `[5", 2000"]` (equilibrium region) with a soft tidal-radius prior in `[2600", 3100"]` (`69–83 pc`, consistent with Harris 2010 `r_t = 48.4' = 2904"` and the `2800"` escape tidal zero-point; adjustable via `--rmax-fit`, `--rt-lo`, `--rt-hi` if Track 3's audit narrows `r_t` further).

### 1.3 Mathematical proof on the core floor (`r < 30"`)
The LIMEPY target excess `Delta_rho_target(r) = (f_u(r) - 1) * j_lum(r)` is **non-monotonic**: it vanishes at `r = 0`, rises to a shell peak `Delta_rho_peak = 16.07 Lsun/pc³` at `r = 175.7"` (with `j_lum(0) = 1238.9 Lsun/pc³`), and falls off at large `r`. Every strictly positive spherical Gaussian (`I_k > 0`, as required by `MassSegregationMGE` and Fortran MGE routines) is **monotonically decreasing** in 3D density: `rho_seg(0) >= rho_seg(r)` for all `r`. Therefore, **any** strictly positive MGE that reproduces the `r ~ 176"` shell peak satisfies the irreducible lower bound:

`rho_seg(0) / j_lum(0) >= max_r Delta_rho_target(r) / j_lum(0) = 1.30–1.40%` per unit `alpha_seg`.

Testing NNLS core up-weighting (`w_core = 20, 100`) on the old `fid_d017` profile confirmed that forcing `core10 < 1%` destroys the `100"–400"` excess (`max|df_U|` jumps from `3.4%` to `11.4%–15.8%`, `max|dM|` from `2.2%` to `8.4%–11.5%`). Instead, replacing the 4 coarse outer `mge.ecsv` knots (`251", 490", 846", 1760"`) with a 16-knot log-spaced basis `sigma in [250", 2200"]` and column-equilibrated NNLS reaches the theoretical floor directly while removing the `800"–2000"` shoulder artifact.

### 1.4 Regenerated node outputs (`optb_regen2_n12`, astro-node-12)
Script SHA-256: `eb2960eded5e4aafefcf03a8e519a3243fafc6fc51be7864e9063beea9ce6e5e`; canonical `mge.ecsv` MD5: `62192bf476d130cef7af759a6e37bbf8`; regenerated `mge_seg_limepy_d017.ecsv` MD5: `60320b8148b010767c1ee7950f0815e0` (copied into `$W/dr4std/grid_v3/input/`).

| template | `delta` | `phi0` | `g` | `r_h` [pc] | `r_t` [″ (pc)] | SB rms [dex] | `eta(30″)` | `eta(287″)` | extra mass | `n_G` | `core10` (lb) | `max\|df_U\|` | `rms(df_U)` | `max\|dM\|` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `low_d012` | 0.12 | 4.743 | 1.480 | 11.12 | 3113″ (82.9) | 0.0298 | 0.044 | 0.025 | 13.26% | 6 | 1.12% (1.15%) | 3.02% | 1.36% | 2.02% |
| `fid_d017` | 0.17 | 4.469 | 1.516 | 11.34 | 3121″ (83.1) | 0.0306 | 0.056 | 0.033 | 17.29% | 6 | 1.37% (1.40%) | 3.86% | 1.72% | 2.56% |
| `high_d023` | 0.23 | 4.392 | 1.460 | 11.58 | 3114″ (83.0) | 0.0295 | 0.076 | 0.045 | 24.15% | 6 | 1.77% (1.84%) | 5.25% | 2.31% | 3.50% |

Fiducial `mge_seg_limepy_d017.ecsv` (`q = 0.9999`, `PA_twist = 0`): 6 positive Gaussians at `sigma = 289.0, 334.1, 516.1, 596.7, 921.8, 1065.6"` (`I = 70.56, 234.39, 9.68, 37.61, 0.018, 2.37 Lsun/pc^2`). Observed oMEGACat VI `eta(30") = 0.088 +/- 0.017`, `eta(287") = 0.049 +/- 0.009` lies at `alpha_seg ~ 1.4–1.6` (model-dependent; retained BHs reduce segregation), well bracketed by the approved prior **`alpha_seg in [0, 1.5]`**.

---

## 2. Option-B A/B Test Design & Pre-Registered Rule (Task 2)

- **Files:** `experiments/fitstat/node_workspace/dr4std/option_b_ab/{run_option_b_ab.py,run_option_b_ab.sh,README.md}` (synced to `$W/dr4std/option_b_ab/`; `--dry-run` verified on node).
- **Test matrix (18 models = 2 anchors × 3 `alpha_seg` × 3 `ml`):**
  - **Anchor 1 (`G1_012_002`):** production grid best (`orblib_012_002/ml02.91/`, `M_BH = 16,498 Msun`, `mscale = 1.968`, `rscale = 0.551`, `q = 0.588`, `p = 0.9405`, `u = 0.9999`, `ml_0 = 2.908`).
  - **Anchor 2 (`G2_007_001_lowM`):** low-`M_BH` best (`orblib_100_006/ml02.91/`, `M_BH = 3,162 Msun`, `mscale = 1.961`, `rscale = 0.721`, `q = 0.472`, `p = 0.9612`, `u = 0.99966`, `ml_0 = 2.915`, sBH at top of old prior).
  - At each `alpha_seg in {0.0, 0.5, 1.0}`, the 3 `ml` points are `ml_c(alpha) + {-0.16, 0.0, +0.16}` with `ml_c(alpha) = ml_0 / (1 + 0.10 * alpha)`:
    - `alpha = 0.0`: `{2.75, 2.91, 3.07}`
    - `alpha = 0.5`: `{2.61, 2.77, 2.93}`
    - `alpha = 1.0`: `{2.48, 2.64, 2.80}`
    This brackets both constant total mass (`ml_0 / (1 + 0.17 alpha)`) and constant core M/L (`ml_0`), and permits a 3-point quadratic minimum cross-check in `ml`.
- **Code & solver:** `$W/dynamite-prod` (`feature/production`, `legacy_settings.directory = default`), quadratic-KL regulariser (`ridge_mode: pearson_kl_mrad`, `admm_rho: 0.3`, `admm_polish_gap: 1e-6`), defaulting to `ridge_kl_lambda = 10.0` and production `legacy` intrinsic rows (overridable via `--kl-lambda` / `--intrinsic-mass-mode` once Track 1 finalises them). Uses PSF = 0 input (`--input-dir` defaults to `$W/dr4std/grid_v3/input/` and accepts `$W/dr4std/pack_v2/`), no dataset weights, no DM, `vesc.weight = 0.0`, `reuse_orblib_across_ml = false`.
- **Pre-registered decision rule (`sigma_mc = 250` per model → `sigma_Delta = sqrt(2) * 250 = 354`; `kappa = 6`):**
  Let `Delta_chi2(g, alpha) = min_{ml} kinchi2(g, 0, ml) - min_{ml} kinchi2(g, alpha, ml)`.
  - **ADOPT (Grid v3 → 8-D, `alpha_seg in [0, 1.5]`):**
    1. `max_{alpha>0} Delta_chi2 >= 1000` (`>= 2.8 sigma_Delta`, `>= 167` in `-2 ln L`) at **both** anchors, OR `>= 1500` (`>= 4.2 sigma_Delta`) at one anchor with `>= 0` at the other; **AND**
    2. Winning `ml*(alpha)` is interior to `[2.15, 3.35]` and `ml*(alpha) * (1 + 0.15 * alpha)` lies within `±10%` of `ml*(0)`; **AND**
    3. Per-dataset `chi2` breakdown confirms the win is NOT driven solely by Gaia diagonal `chi2` while HST/MUSE/RVS degrade (important given the Track-1 Gaia diagonal-vs-exact anomaly).
    *(Prerequisite before launching 8-D Grid v3: Track 2's escape-potential Option-B fix merged in `$W/dynamite-prod` and `dynamite_analysis`.)*
  - **REJECT (keep Grid v3 7-D, `alpha_seg = 0`):** `max Delta_chi2 < 1000` at both anchors, OR improving one degrades the other by `> 500`, OR gain is purely Gaia diagonal `chi2`.
  - **AMBIGUOUS:** `Delta_chi2 in [500, 1000]` consistently at both anchors → user review.
- **Launch request (gated on Track 2 building `$W/dynamite-prod`):**
  - Footprint: 18 models on 64 cores, `~75 GB` peak RSS, `~200 GB` disk, `~3.8–4.5 h` wall with DOP853 (`~2.5–3.0 h` with DPRKN8).
  - Command: `$W/launch.sh optb_ab_n12 "bash $W/dr4std/option_b_ab/run_option_b_ab.sh --kl-lambda 10 --intrinsic-mass-mode legacy"` (swap flags if Track 1 selects different values, or pass `--input-dir $W/dr4std/pack_v2` if Pack v2 is ready).

---

## 3. `rscale-sbh` Prior Bound & Grid v3 Generator / Budget Design (Task 3)

### 3.1 Physical & empirical justification of `log10 rscale-sbh in [-0.3, 0.5]`
`mge_sbh_cmc5e3.ecsv` has total mass `M_tot = 46,783 Msun`, `r_10 = 15.7"`, 3D half-mass radius `r_h,3D = 99.3" = 2.64 pc`, and innermost Gaussian `sigma_0 = 3.44"` at `(mscale, rscale) = (1, 1)`.

| `log10 rscale` | `f_r` | `sigma_0` [″] | `r_h,3D` [″ (pc)] | `M(<5″)/M_tot` | `M(<10″)/M_tot` | `M(<30″)/M_tot` | `M(<100″)/M_tot` | `t_rh,BH` (`M=2e5`, `m=15`) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| −0.60 | 0.25 | 0.87 | 24.9″ (0.66) | 0.127 | 0.249 | 0.546 | 0.837 | 4 Myr |
| −0.50 | 0.32 | 1.09 | 31.4″ (0.84) | 0.101 | 0.198 | 0.489 | 0.787 | 7 Myr |
| **−0.30** | **0.50** | **1.73** | **49.8″ (1.33)** | **0.067** | **0.127** | **0.365** | **0.676** | **13 Myr** |
| +0.00 | 1.00 | 3.44 | 99.3″ (2.64) | 0.026 | 0.068 | 0.188 | 0.502 | 38 Myr |
| +0.30 | 2.00 | 6.87 | 198.1″ (5.28) | 0.005 | 0.027 | 0.096 | 0.312 | 106 Myr |
| **+0.50** | **3.16** | **10.89** | **313.9″ (8.36)** | **0.001** | **0.009** | **0.065** | **0.198** | **200 Myr** |

- **Why Grid v1 hit `-0.301`:** In Grid v1, `mscale` was capped at `2.0` (`93.6k Msun`). Every top model piled onto that ceiling (`1.92–1.99`), so squeezing `rscale -> 0.50` was the only way to place `~34k Msun` inside `30"`. Moreover, in the 156 turbo+lowmbh models, `rscale` has ARD lengthscale `2.03` (nearly linear slope across the box), so L-BFGS on the GP mean automatically ran to the wall `-0.301`, even though the actual global best model (`lowmbh/A` `007_001` at `M_BH = 3.2k`, `kinchi2 = 550,606`) sits **interior** at `rscale = 0.721` (`log10 rscale = -0.142`).
- **Why `-0.3` is the physical floor:** At `log10 rscale = -0.3` (`r_h,3D = 1.33 pc`, `~0.36 r_c,star`), a `2e5 Msun` BH subcluster already puts `25k Msun` inside `10"` and `73k Msun` inside `30"`. Below `-0.3`, `r_h,3D < 1 pc` has a self-relaxation time of only `~4–10 Myr` (immediately re-expanded by binary-BH heating to `1–3 pc` in CMC/N-body models of omega Cen) and `sigma_0 <= 1"` collapses into an effective point-mass IMBH inside the inner HST apertures. Widening `rscale` to `[-0.5, 0.5]` would also inflate the already `7.46×` expanded Grid v3 prior volume to `9.33×`.
- **Decision:** Keep **`log10 rscale in [-0.3, 0.5]`** (`r_h,3D = 1.33–8.36 pc`, spanning from a compact BH core to the stellar half-light radius). Verify post-grid via `posterior_kappa.py`'s `mass_within_2pct_of_bound` flag; extend downward only if posterior mass still piles up at `-0.3` once `mscale` is free up to `10`.

### 3.2 Audit of DYNAMITE `BayesOptGenerator` vs Fixed-Noise Posterior-Targeted Design
Direct code audit of `pjs902/dynamite` `feature/production-v3-kl:dynamite/parameter_space.py`:
1. **Unwarped raw `-chi2` fit with learned noise (`fit_gp`, L166–204):** Fits `SingleTaskGP(X_t, -chi2)` over **all** completed rows including `10^5–10^6` far-field walls, with learned homoscedastic noise — no `linlog` warp, no basin cut, no fixed `sigma_mc`. Doc 15 F2 showed learned noise collapses (`82` at `N = 184`) or inflates uncontrollably.
2. **Broken `_sample_annealed_members` (L231–261):** Computes `w = np.exp((mu - mu.max()) / tau)` where `mu` is RAW `-chi2` (`O(10^4)`) and `tau` decays from `1.0 -> 0.05` (`n_annealed_members = batch_size // 4 = 3` per batch). Every candidate except the single max has `w = exp(-1000) = 0`, so 3 of 12 candidates silently fall back to uniform Sobol draws.
3. **Optimization vs posterior basin coverage (`qLogNEI` + `trust_region`):** `qLogNEI` + shrinking ARD trust region targets the single minimum, starving the broader `dy < 3–5k` basin and M_BH–sBH ridge. Also `optimize_acqf` hard-codes `raw_samples = 128`, `num_restarts = 10` (flagged by its own TODO as undersized for 7–8D).
4. **No `dynamite` core edits required:** Driving Grid v3 via `grid_v3_driver.py` (`PooledModelIterator` + `_NoOpGen`, matching `run_lowmbh.py` and `active_gp_inference_v2.py`) keeps Track 2's `feature/production` branch clean and unblocked. *(Recommendation to Track 2 for future cleanup, non-blocking: fix `_sample_annealed_members` to normalize `mu` by `std(y)` or `T`, and add an optional fixed-noise / linlog mode to `fit_gp`.)*

### 3.3 Exact scaling law & quantitative 7-D benchmark on the 156 real turbo+lowmbh models
- **Scaling law:** At `kappa = 6.0` and `sigma_mc = 250`, one evaluation has noise `sigma_mc / kappa = 41.7` in `-2 ln L` (`20.8` nats in `ln L`). For per-draw ESS `>> 1` under `exp(-f / (2 kappa))`, basin epistemic SD must satisfy `sd_epi <= 2 kappa = 12` in `chi2` units. Even concentrating all `N = 252` models at a single 0-D point gives `250 / sqrt(252) = 15.7 > 12`; across `15` basin cells in 7D, `sd_epi ~ 65–300 >> 12`. Reaching `ESS >> 1` at `kappa = 6` on ~250 models would require `sigma_mc <= ~40–50` (and even at `sigma_mc = 40` in our 7-D simulation, `epi3k = 325` still gives `ESS = 1.0`).
- **Scientifically relevant convergence target:** From `lowmbh/A`, `0.1 dex` in `M_BH` corresponds to `~450` in `kinchi2` (`0.3 dex` → `~1,550`). Driving `epi_sd(dy < 3k) <= 1.5 * sigma_mc (~375)` resolves the basin to `<= 0.08–0.10 dex` (`20–25%`), well below the `~50%` (`0.18 dex`) centre systematic, and makes the `kappa_vdb = 1263` posterior converged (`ESS ~ 250–285`).

**Benchmark on the real 156-model landscape (`N = 240`, batches of 12, fixed-noise Matérn-5/2 ARD GP, evaluated on 2,500 dense feasible points with 59 points in `dy < 3k` and 178 in `dy < 5k`):**
Real 156-model fixed-250 GP ARD lengthscales: `ml 0.301`, `q 0.473`, `u 0.655`, `m-bh 0.935`, `mscale 1.289`, `p 1.317`, `rscale 2.034` (analytic LOO on `b5k`: `RMSE = 880`, `in68 = 0.61`, `in95 = 1.00`).

| Strategy (`N = 240`, 20×12) | `sigma_mc` | `n(dy<3k)` | `n(dy<5k)` | `RMSE(dy<3k)` | `epi_sd(dy<3k)` | `epi_sd(dy<5k)` | `k=6 ESS` | `k=6 logM` (truth `3.611`) | `k=1263 ESS` | `k=1263 logM` (truth `[3.522, 3.749, 4.021]`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `S1: BayesOpt + ARD TR` (24+216) | 250 | 164 | 174 | 511 | 539 | 704 | 1.0 | `[3.611, 3.611, 3.651]` | 270 | `[3.526, 3.760, 4.002]` |
| `S2: Fixed-noise BAPE T=2000` (48+192) | 250 | 49 | 76 | **276** | **245** | **307** | 1.0 | `[3.611, 3.611, 3.611]` | 285 | `[3.521, 3.725, 3.992]` |
| **`S3: Two-stage BAPE 2000→1000` (48+72+120)** | **250** | **79** | **85** | **336** | **299** | **392** | **1.0** | **`[3.611, 3.611, 3.611]`** | **285** | **`[3.521, 3.716, 3.973]`** |
| `S2b: Fixed-noise BAPE T=1200` (48+192) | 250 | 45 | 51 | 825 | 454 | 547 | 1.0 | `[3.611, 3.611, 3.652]` | 237 | `[3.505, 3.696, 3.962]` |
| `S2c: Fixed-noise BAPE T=800` (48+192) | 250 | 52 | 61 | 681 | 418 | 537 | 1.0 | `[3.611, 3.611, 3.611]` | 285 | `[3.521, 3.729, 3.977]` |
| `S4: Adaptive BAPE 1.5*sd` (48+192) | 250 | 78 | 83 | 899 | 399 | 502 | 1.0 | `[3.611, 3.611, 3.611]` | 254 | `[3.504, 3.682, 3.938]` |
| `S4: Adaptive BAPE` (if KL cuts noise) | 100 | 69 | 74 | 768 | 431 | 521 | 1.0 | `[3.611, 3.611, 3.611]` | 243 | `[3.502, 3.680, 3.950]` |
| `S4: Adaptive BAPE` (if KL cuts noise) | 40 | 92 | 96 | 438 | 325 | 427 | 1.0 | `[3.611, 3.611, 3.611]` | 248 | `[3.505, 3.694, 3.955]` |

**Key empirical lesson:** Starting BAPE at `T_acq < sd_epi` (`T = 400, 800, 1200` right after Sobol warmup) over-concentrates onto a single noisy Sobol winner and degrades basin RMSE by `2–3×`. Starting at `T_acq = 2000` for discovery (`N = 48 -> 120`) pins down all 7 ARD lengthscales cleanly; then stepping to **`T_acq = 1000`** (`S3`, `N = 120 -> 240`) places **60% more models inside `dy < 3k`** (`79` vs `49`) while holding `epi_sd(dy < 3k) = 299` (`1.2 * sigma_mc`) and `RMSE = 336` — beating `BayesOpt + TR` by `1.8×` in epistemic SD and `1.5×` in RMSE, and recovering the exact `k = 6` peak and `k = 1263` quantiles within `0.03–0.05 dex`.

### 3.4 Adopted Grid v3 Budget & Schedule (`grid_v3_driver.py`, 252 models = 21 batches of 12)
- **Batch size:** `12` (matches 64-core `PooledModelIterator` throughput with zero partial-batch tail waste).
- **Phase 1 — Global Space-Filling Warmup (48 models = 4×12):** Feasible scrambled Sobol across the full prior box (sized for the `7.46×` larger Grid v3 volume; zero escape cut).
- **Phase 2a — Basin Discovery (72 models = 6×12, `N = 48 -> 120`):** Fixed-noise (`sigma_mc` from Track 1, default `250`) `linlog` Matérn-5/2 ARD GP + 15-pt Gauss–Hermite KB-BAPE at `T_acq = 2000` on a 10,000-point defensive candidate pool (5k global Sobol + 5k multi-scale local around top 12).
- **Phase 2b — Basin Densification (120 models = 10×12, `N = 120 -> 240`):** Same GP and pool, `T_acq = 1000`.
- **Phase 3 — Built-in Blind Verification & Noise Calibration (12 models = 1×12, `N = 240 -> 252`):** `6` IID basin verification draws (predictions saved to `preregister_verify.json` before execution for unbiased OOS RMSE/z-scores) + `6` `ml`-perturbed (`±1e-6, +2e-6`) replicas (`3` at best model, `3` at second distinct model) to measure `sigma_mc` directly on Grid v3 code + pack v2. All 12 fold into the final `posterior_kappa.py` GP.
- **Stopping rule:** **Fixed budget (`N = 252` models).** No early stop gate. `T_acq` is strictly a design parameter and never enters `posterior_kappa.py`.

---

## 4. Grid v3 Config Generator, Pre-Launch Gate, & Footprint (Task 4)

### 4.1 Deliverables (committed in `veldist` & synced to `$W/dr4std/grid_v3/`)
- `experiments/fitstat/node_workspace/dr4std/grid_v3/stage_grid_v3.py`: regenerates `config_draft.yaml` from `config_turbo_v3.yaml` with all approved decisions:
  - `legacy_settings.directory: default` (`PYTHONPATH=$W/dynamite-prod`), `output_directory: $W/dr4std/grid_v3/NGC5139_output/`, `input_directory: $W/dr4std/pack_v2/` (auto-drops `lvm` if absent from `pack_v2`).
  - Priors: `log10 M_BH [2.0, 5.0]`, `log10 mscale [-0.3, 1.0]`, `log10 rscale [-0.3, 0.5]`, `ml [2.1, 3.4]`, `q [0.2, 0.75]`, `p [0.9, 0.999]`, `u [0.95, 0.9999]`.
  - Regulariser: `ridge_mode: pearson_kl_mrad`, `ridge_kl_prior: mass_radmass`, `ridge_kl_prior_floor: 1.0e-5`, `admm_rho: 0.3`, `admm_polish_gap: 1.0e-6` (`ridge_lambda` removed).
  - Dead `escape_feasibility` block removed and asserted absent; `vesc.weight: 0.0`; no dataset weights; no DM; PSF = 0; `qgrid_light_only: true` (re-integrate final selected models with `false`).
  - **Only 3 TODO sentinels remain:** `TODO_track1_lambda`, `TODO_track1_mass_mode`, `TODO_option_b_ab` (`--seg-decision drop_7d` for 7-D default, `keep_8d` for 8-D `alpha in [0, 1.5]`).
- `experiments/fitstat/node_workspace/dr4std/grid_v3/check_grid_v3_gate.py`: strict pre-launch gate verifying all 11 invariants (zero TODOs, `$W/dynamite-prod` branch `feature/production` + clean git + commit SHA, compiled Fortran executables inside checkout, `pearson_kl_mrad`/`admm_rho`/`admm_polish_gap` implemented in `weight_solvers.py`, `pack_v2` manifest MD5s, PSF = 0 on all LOS ECSVs & `data.py` ProperMotions, all kinematic weights `1.0` & no `dataset_weights`, `dh.contributes_to_potential: false`, no `escape_feasibility`, clean output dir). Tested on node: exits 1 cleanly listing the exact 3 remaining TODOs + unbuilt `$W/dynamite-prod` + missing `pack_v2`.
- `experiments/fitstat/node_workspace/dr4std/grid_v3/{grid_v3_driver.py,run_grid_v3.sh,config_draft.yaml,README.md}`.

### 4.2 Tidal radius & `orblib_settings.logrmax` consistency
- `orblib_settings.logrmax = 3.7` (`5012" = 133.5 pc`) is **not** a kinematic equilibrium cutoff: `mge.ecsv`'s outermost Gaussian has `sigma = 1773"`, so `logrmax = 3.7 = 2.83 * sigma_max` is required so the orbit energy grid and MGE potential enclose `99.98%` of the luminous model mass without truncating outer-shell potentials.
- The physical equilibrium boundary is enforced separately by: (a) Track 3's Gaia PM/RVS outer membership/radius cut in `pack_v2`, (b) the Option-B LIMEPY model's SB fit `[5", 2000"]` and tidal radius `r_t = 3121"` (`83.1 pc`), and (c) the escape-velocity tidal zero-point `r_t ~ 2800–2900"` in `posterior_kappa.py` (Harris 2010 `48.4' = 2904"`). These roles are now explicitly documented in `config_draft.yaml`.

### 4.3 Footprint & wall-time estimate for 252 models (21 batches of 12, 64 cores)
Baseline from doc 13 §1.1 (production DOP853, 12 models/batch on 64 cores): `2.41–2.81 h` per batch (`~8.8–9.5 h` chunk wall-sum + `~14 min` NNLS per model; `~12.8 CPU-h/model`). Under `production-v3-kl`: Gram build + active-set KL finish (`rho = 0.3`, `gap = 1e-6`) is `~15%` faster on NNLS (`~1,100 s` Gram + `~300 s` ADMM/finish on B1; plain files faster than B1's bz2) — net `~5–10%` faster per batch than Grid v1.

| Configuration (252 models, 64 cores) | Wall / 12-model batch | Total wall (21 batches) | Peak RSS | Compressed disk (`~11 GB/model`) |
|---|---:|---:|---:|---:|
| **7-D, DOP853 (`production-v3-kl`)** | `2.2–2.5 h` | **`46–52 h` (~2.0 d)** | `~75 GB` (`3 × 16`-thread solves) | `~2.8 TB` |
| **7-D, DPRKN8** (if Track 5 adopts; `~1.7×` integration → `~30%` total CPU cut) | `1.6–1.8 h` | **`33–38 h` (~1.5 d)** | `~75 GB` | `~2.8 TB` |
| **8-D (`+alpha_seg`), DOP853 / DPRKN8** | `+0.5–1%` (6 spherical Gaussians in potential) | **`46–53 h` / `33–38 h`** | `~75 GB` | `~2.8 TB` |

*Note on 8-D vs 7-D budget:* Per-model runtime change is `< 1%`, so a 252-model 8-D grid has identical wall time and disk footprint, with `~15–20%` larger basin epistemic SD due to the 8th dimension (acceptable only if the Option-B A/B passes its pre-registered threshold). If LVM is dropped in `pack_v2`, NNLS row count drops by `< 1%` (LVM is 36–130 bins vs 382k HST PM rows), so wall time is unchanged.

---

## 5. What Was Not Checked / Remaining Dependencies

- **`optb_regen2_n12` exit 0 verified:** All three templates (`low_d012`, `fid_d017`, `high_d023`) completed cleanly, `mge_seg_limepy_d017.ecsv` (`md5=60320b8148b010767c1ee7950f0815e0`) and `option_b_mge_fit.json` are pulled back into `veldist` and staged in `$W/dr4std/grid_v3/input/`.
- **Option-B A/B execution:** Not launched yet — awaits Track 2 building `$W/dynamite-prod` (`feature/production`) and Track 1's final `lambda` / `intrinsic_mass_mode` (or launch immediately with `lambda = 10` + `legacy` rows once `$W/dynamite-prod` is built).
- **Pack v2 manifest format:** `check_grid_v3_gate.py` supports both `manifest.json` (`{"files": {name: md5_or_dict}}`) and `MANIFEST.md5` (`<md5> <filename>`); confirm Track 3's pack builder uses one of these two schemas.
- **`grid_v3_driver.py` live end-to-end smoke test:** Syntax- and lint-checked on laptop and `ENV_mkl`, not run live against `$W/dynamite-prod` yet (checkout does not exist yet); run `--dry-run` on node once `$W/dynamite-prod` is built.
- **GP benchmark caveat:** The 7-D benchmark in §3.3 used the real 156-model GP mean as ground truth on the Grid v1 box (not the 7.46× wider Grid v3 box, where no real models exist yet at `mscale > 2` or `M_BH < 3.2k`). Phase 1's 48 Sobol points and Phase 2a's `T_acq = 2000` discovery stage are explicitly sized to absorb that wider volume.

---

## 6. Locked Production Stack Update (2026-12-17 22:15 UTC)

All upstream Grid v3 dependencies are now locked and verified, and every script under `dr4std/option_b_ab/` and `dr4std/grid_v3/` has been updated, linted, and synced to `$W`.

### 6.1 Locked stack verified in `$W/dynamite-prod-v2` (`9da0f3d`) & `$W/dynamite_analysis-prod` (`14d36ef`)
- **Engine:** `$W/dynamite-prod` (after atomic swap from `$W/dynamite-prod-v2` @ `feature/production` `9da0f3d`): fused AVX-512 `libfast_orblib.so` + `libmf_nnls.so` + `libqp_gram.so`, `DYNAMITE_PM_FLOAT32=1` (`0 ULP`, saves `~1.7 TB`), `defer_orblib_compress: true`, `MKL_ENABLE_INSTRUCTIONS=AVX512_E4`, `MKL_THREADING_LAYER=GNU`, `GOMP_SPINCOUNT=0`, `OMP_WAIT_POLICY=PASSIVE`, unpinned threads (`unset OMP_PROC_BIND OMP_PLACES KMP_AFFINITY`).
- **Option-B escape-term fix verified:** `$W/dynamite_analysis-prod` (`feature/production` @ `14d36ef`, 76/76 tests passed) includes `MassSegregationMGE` exhaustively in `escape.py`, `escape_chi2.py`, and `escape_feasibility.py`. Both `run_option_b_ab.sh` and `run_grid_v3.sh` prepend `$W/dynamite-prod:$W/dynamite_analysis-prod` to `PYTHONPATH`.
- **Integrator / Mass / Solver:** `orblib_settings.integrator: dprkn8`, `intrinsic_mass_mode: shell_plus_outer_polar` (`fix1b` — **no longer a TODO**), `nnls_solver: mf_wseqp` (`mf_wseqp_tol: 1e-10`, `mf_wseqp_precision: mixed`), `ridge_mode: pearson_kl_mrad`.
- **Data pack:** `$W/dr4std/pack_v2_gg_floor/` (4 datasets: HST PM elliptical DR4 add-back, Gaia DR4 PM, MUSE, Gaia DR4 RVS; **LVM dropped**; unified `gg_core` + `multinomial_floor=True`; `MANIFEST.ecsv` MD5-verified). Neither `optb_ab` nor `stage_grid_v3.py` writes into the frozen pack: when `seg` is active, a read-only symlinked input directory is staged alongside canonical `mge_seg_limepy_d017.ecsv`.
- **ONLY TWO TODO sentinels remain in `config_draft.yaml`:** `TODO_wave3_kl_lambda` (from Wave 3 validation) and `TODO_option_b_ab` (from `optb_ab`).

### 6.2 Locked rule (`reuse_orblib_across_ml: false`) & `e17a5cf` commit floor
`pjs902/dynamite` `feature/production` @ **`e17a5cf`** (verified in `$W/dynamite-prod-v2`, 20/20 pytest, `gap = 9.0e-29`, `max|Δw| = 3.86e-13`, `|Δχ²| = 3.02e-13`, `symd = 0`) adds exact separable Kronecker 2D CDF-spline velocity regridding (`mf_set_pm_rebin`) in `libmf_nnls.so` — giving 100% algebraic parity with standard DYNAMITE when `sf != 1`.
- **Hard-locked production rule (`reuse_orblib_across_ml: false`):** `cdf_regrid_matrix(kind='spline')` itself creates `14–400` negative cell masses per aperture on narrow orbit peaks at every `sf != 1`, and `kind='linear'` smears histograms by `Δv²/6` per axis — errors far exceeding our new `σ_mc ≈ 28` (`docs/ml-reuse-investigation.md`). Therefore **`reuse_orblib_across_ml: false`** is **hard-locked** in BOTH `optb_ab` and `grid_v3` and enforced unconditionally by `check_grid_v3_gate.py`.
- **Commit floor:** Both `run_option_b_ab.py` and `check_grid_v3_gate.py` require `feature/production >= e17a5cf` (and verify `mf_set_pm_rebin` in `libmf_nnls.so`), ensuring clean production parity with zero overhead at `sf = 1`.

### 6.3 Updated 252-model workflow & revised wall/disk estimates (`6.4–6.8 core-h/model`, `PM_f32`)
- **Sampling (`grid_v3_driver.py`, 252 models = 21 × 12):** Wave 1 Sobol (`120` models, 10×12) → Wave 2 GP-weighted Sobol active infill (`60` models, 5×12, $a(\theta) = p_{\rm GP}(\theta)\,\sigma_{\rm GP}(\theta)$ with Kriging-Believer Schur downdates) → Wave 3 tight GP-weighted Sobol (`60` models, 5×12, targeting the $3\sigma$ credible region) → final 12-model verification + replica batch (`6` blind IID draws + `6` `ml`-perturbed replicas).
- **Posterior & Evidence (`run_grid_v3_pocomc.py`):** Vectorized `pocoMC` on the converged fixed-noise `LinLogFixedNoiseGP` surrogate (`logZ ± logZ_err`, kinematics-only and optional soft Goold+26 escape term via `$W/dynamite_analysis-prod`), plus 64 joint GP posterior function draws checking `epistemic_width_frac < 10%`.
- **Revised wall & footprint estimates (`reuse_orblib_across_ml: false`, exact `mf_wseqp`):**
  - **`optb_ab` (18 fresh models, `reuse_orblib_across_ml: false`, >= `e17a5cf`):** `~119 core-h` → **`~1.9 h` on 64 cores (`~1.2 h` on 96 cores)**, `~75 GiB` peak RSS, `~100 GB` disk.
  - **Grid v3 (252 models):** `~1,660 core-h` → **`~25–27 h` (~1.1 d) on 64 cores (`~17–19 h` on 96 cores)**, `~75–100 GiB` peak RSS, `~1.1 TB` compressed disk (`check_grid_v3_gate.py` enforces `>= 2.0 TiB` free headroom).

---

## 7. Option-B A/B Final Results, `adelie` OpenMP Fix, and 7-D Grid v3 `GATE-PASS` (2026-12-18 02:26 UTC)

### 7.1 Critical runtime bug caught & fixed (`adelie/__init__.py:19` `OMP_PROC_BIND=TRUE`)
During the initial `optb_ab_n11` launch, all 64 `libgomp`-linked `orblib_new_mirror` integration chunks stalled at **`3.6%` CPU** (`0/504` chunks finished in 55 min) with `Cpus_allowed_list: 0` and `Threads: 16` (`1,024` threads fighting on Core 0).
- **Root cause (verified via Python `os._Environ.__setitem__` hook):** `run_option_b_ab.sh` ran `unset OMP_PROC_BIND`; during `import dynamite`, `adelie/__init__.py:19` executed `os.environ.setdefault("OMP_PROC_BIND", "TRUE")` (and `GOMP_SPINCOUNT=1000000` if unset). `PooledModelIterator._spawn_chunk()` passed that poisoned environment to all 64 `orblib_new_mirror` chunks.
- **Fix (committed `08cf6fc`, synced & verified live on `optb_ab_v2_n11`):** Export `OMP_PROC_BIND=false` (never `unset`!) and parent `OMP_NUM_THREADS=1` (`PooledModelIterator` sets `ic_threads` for IC prep and `MKL_NUM_THREADS=16` inside `_init_weight_worker` for NNLS), enforce before/after `import dynamite` in `run_option_b_ab.py`, `grid_v3_driver.py`, and `run_grid_v3_pocomc.py`, and gate in `check_grid_v3_gate.py`.
- **Verified speedup on `optb_ab_v2_n11`:** `64/64` `orblib_new_mirror` chunks flew at **`72–98%` CPU**, **`NLWP = 1`**, **`Cpus_allowed_list: 0-191`**, with `MF-WSEQP` hitting `416–618 GF/s` (`108–171 s` solve time).

### 7.2 Option-B A/B Results (`optb_ab_v2_n11`) — **DECISIVE `REJECT_KEEP_7D`**
Run on `$W/dynamite-prod` (`d570e57`), `$W/dynamite_analysis-prod` (`14d36ef`), `pack_v2_gg_floor`, `DPRKN8`, `fix1b`, `mf_wseqp`, `pearson_kl_mrad` (`λ = 0.50`), `reuse_orblib_across_ml = false`, `DYNAMITE_PM_FLOAT32=1`. (`16/18` models completed NNLS before `SIGTERM`/exit 143 at `02:18:52Z`, including **all 9/9 G1 models** and **all 3 lowest-`ml` winners + 7/9 G2 models**; scorecard saved to `experiments/fitstat/node_workspace/dr4std/option_b_ab/ab_scorecard.json`.)

| Anchor | `α_seg` | `ml_lo` (`kinchi2`) | `ml_mid` (`kinchi2`) | `ml_hi` (`kinchi2`) | Best `kinchi2` | Quad-min `ml` (`kinchi2`) | **`Δχ²` (`α=0` − `α`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`G1_012_002`** (`16.5k`) | **`0.0`** | `2.7481` (**`11,607.89`**) | `2.9081` (`12,747.91`) | `3.0681` (`15,581.84`) | **`11,607.89`** | `2.720` (`11,582.6`) | **`0.0`** |
| | `0.5` | `2.6096` (`11,903.67`) | `2.7696` (`12,622.60`) | `2.9296` (`15,182.33`) | `11,903.67` | `2.627` (`11,892.6`) | **`−295.8` (WORSE)** |
| | `1.0` | `2.4837` (`12,373.65`) | `2.6437` (`12,671.16`) | `2.8037` (`14,971.47`) | `12,373.65` | `2.540` (`12,248.2`) | **`−765.8` (WORSE)** |
| **`G2_007_001_lowM`** (`3.2k`) | **`0.0`** | `2.7549` (**`11,849.75`**) | `2.9149` (`13,117.59`) | `3.0749` (`16,076.08`) | **`11,849.75`** | `2.721` (`11,812.7`) | **`0.0`** |
| | `0.5` | `2.6161` (`12,166.93`) | `2.7761` (`12,981.16`\*) | `2.9361` (`15,645.19`) | `12,166.93` | `2.633` (`12,155.0`) | **`−317.2` (WORSE)** |
| | `1.0` | `2.4899` (`12,658.78`) | `2.6499` *(cut)* | `2.8099` *(cut)* | `12,658.78` | *(monotonic ↑)* | **`−809.0` (WORSE)** |

\* **Solver certification audit (`15/16` certified to `gap = 4.5e-19 .. 7.3e-18`):** One model (`orblib_200_013/ml02.78`, `G2`, `α = 0.5`, `ml = 2.7761`) hit `MF-WSEQP (mixed): certified=False, gap=7.309e+03, rounds=80` (`FEAS#5` polish cycling). **Flag for Track 2 before Grid v3 launch:** inspect `$W/dr4std/option_b_ab/NGC5139_output/models/orblib_200_013/` and add an automatic pure-`float64` or `admm` retry whenever `mf_wseqp (mixed)` returns `certified=False` so `0/252` Grid v3 models land uncertified.

**Verdict (`REJECT_KEEP_7D`):** Adding the LIMEPY mass-segregation potential (`α_seg > 0`) monotonically and overwhelmingly **degrades** the fit at BOTH anchors (`+296 / +317` worse at `α = 0.5`, `+766 / +809` worse at `α = 1.0`, and `+310 / +342` worse even at the quadratic-profiled `ml` minima, with `ml_opt ≈ 2.72` comfortably inside `[2.1, 3.4]`). Under Rule A4, **Grid v3 is locked as 7-D (`alpha_seg = 0`, `seg` component omitted)**.

### 7.3 `pack_v2_gg_floor` GP Scale Calibration & 7-D Grid v3 **`GATE-PASS`**
- **Recalibrated GP warp & acquisition defaults (`8f59d02`):** Because `pack_v2_gg_floor` drops total `kinchi2` from `~553k` (`κ ≈ 6`) to `~11.6k–14.3k` (`κ ≈ 0.6–1.2`, `cf01 − 012 = 1,556`), `grid_v3_driver.py` and `run_grid_v3_pocomc.py` defaults were rescaled to `basin_cut = 2500.0`, `t_wave2 = 60.0` (adaptive `max(60, 0.75 * basin_sd)`), `t_wave3 = 20.0`, `sigma_mc = 5.0` (CLI-overridable).
- **Staged & verified `GATE-PASS` on `astro-node-12` (2026-12-18 02:25 UTC):**
  - `stage_grid_v3.py --kl-lambda 0.50 --seg-decision drop_7d` regenerated `config_draft.yaml` (**zero TODOs**, 7-D, `kl_lambda = 0.5`, `dprkn8`, `fix1b`, `mf_wseqp`, `reuse_orblib_across_ml = false`, `pack_v2_gg_floor`, 4 datasets, no LVM, no DM, no dataset weights, no `escape_feasibility`).
  - `check_grid_v3_gate.py --config $W/dr4std/grid_v3/config_draft.yaml --dynamite-dir $W/dynamite-prod --check-env` printed **`GATE-PASS`**: `dynamite` `feature/production @ d570e576` (clean, `mf_set_pm_rebin: true`), `dynamite_analysis @ 14d36ef5` (clean), `14/14` pack manifest MD5s verified, `PSF = 0` verified on all 4 datasets, `DYNAMITE_PM_FLOAT32=1` & `OMP_PROC_BIND=false` verified, `425.14 TiB` disk free.
- **Ready-to-launch Grid v3 command (coordinator only, after `astronodes` precheck + optional Track-2 `mf_wseqp` uncertified-fallback patch):**
  ```bash
  $W/launch.sh grid_v3_n12 "bash $W/dr4std/grid_v3/run_grid_v3.sh --sigma-mc 5.0"
  ```
  (Pass `--sigma-mc <MEASURED>` once `pack_v2_gg_floor` replica `σ_mc` is locked; `run_grid_v3.sh` automatically enforces `check_grid_v3_gate.py --check-env` before spawning a single model.)
