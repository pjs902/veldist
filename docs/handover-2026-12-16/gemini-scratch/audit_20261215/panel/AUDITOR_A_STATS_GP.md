# Independent Auditor A Report — Statistical & Bayesian Inference Referee

**Auditor Role:** Independent Auditor A (Statistical & Bayesian Inference Referee)  
**Date:** 2026-12-15  
**Mode:** Strictly read-only audit of primary code, live remote outputs on `astro-node-11` (`$W = /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat`), and in-memory counterfactual GP / `pocoMC` / GP-GLS verification runs.  

**Primary Sources Audited Directly:**
- Local: [`active_gp_inference.py`](file:///Users/pesmith/research/veldist/experiments/fitstat/inference/active_gp_inference.py) (`1,713` lines; verified diff against remote `1,709`-line copy: only `ard_lengthscales` key addition in `loo_diagnostics.json`)
- Local: [`LOCAL_AUDIT_REPORT.md`](file:///Users/pesmith/.gemini/antigravity-cli/brain/93ff92ad-8761-483f-b94f-be5d2dca821c/scratch/audit_20261215/LOCAL_AUDIT_REPORT.md) & [`audit_pillar1_gp.py`](file:///Users/pesmith/.gemini/antigravity-cli/brain/93ff92ad-8761-483f-b94f-be5d2dca821c/scratch/audit_20261215/audit_pillar1_gp.py)
- Remote (`astro-node-11`):
  - `$W/dr4std/grid/NGC5139_output/all_models.ecsv` (`160` rows, `153 -> 154` `all_done` during audit; `iter 0..5` Legacy `n=52`, `iter 6..14` Turbo `n=102`)
  - `$W/dr4std/inference/dr4grid_posterior/{convergence_history.json,loo_diagnostics.json,surrogate_posterior_current.npz,evaluated_models.npz}` (live Round 6, `N = 148`)
  - `$W/dr4std/inference/{run_dr4grid_inference.sh,synth_val/inference_summary.json}`
  - `$W/dr4std/grid/{config.yaml,config_turbo_v3.yaml}`

---

## Executive Verdict

> ### **VERDICT: `MUST RE-FIT SURROGATE OFFLINE`**
> *(Do **NOT** publish the current `N = 148` `dr4grid_posterior` surrogate posteriors or `logZ` values. You do **NOT** need to discard/re-integrate the `154` existing orbit libraries for GP-surrogate reasons, **provided** you (1) fix the GP noise/warp/LOO/cloud bugs and refit offline, (2) run a true IID Phase-4 verification batch, (3) pass a 1-model same-parset Legacy-vs-Turbo parity check, and (4) either re-solve NNLS offline with per-dataset tempering $T_d$ or explicitly reframe bulk `kinchi2` as HST+Gaia PM-dominated with MUSE/LVM/RVS as external checks.)*

---

## 1. Is the Current `N = 148` GP Surrogate Trustworthy for Paper 1?

**Short answer: NO.** The `N = 148` GP surrogate is **severely overfit to Monte Carlo noise**, exhibits a **200× train/LOO gap**, suffers **exploded epistemic uncertainty and collapsed importance-sampling ESS**, hides its true LOO error behind a **22–36% reporting bug**, and retains a **`+1.91σ` upward bias at the posterior peak (`dy < 2k`)**.

### 1.1 Live Round-by-Round Failure Anatomy (`convergence_history.json`, Rounds 0–6)

Direct readout of `$W/dr4std/inference/dr4grid_posterior/convergence_history.json`:

| Rnd | $N$ | $y_{\min}$ | $\hat\sigma_{\chi^2}(1\text{k})$ | LOO `<10k` *(buggy)* | LOO `<30k` *(buggy)* | `medEpi` | `epi/n` | `epi/T` | `maxE/S` | `logZ_abs` | `logZ_marg_abs` | $\Delta\log Z_{\rm epi}$ | $M_{\rm BH}$ meanGP | $M_{\rm BH}$ marg (`[q16, q84]`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 76 | 554,663.0 | 1,269.1 | 4,696 | 8,519 | 3,509 | 2.76 | 1.75 | 0.42 | −146.82 | −146.36 | 0.44 | 20,384 | 20,631 `[14.4k, 34.5k]` |
| 1 | 88 | 554,663.0 | 1,172.3 | 3,902 | 7,746 | 3,220 | 2.75 | 1.61 | 0.37 | −147.00 | −146.56 | 0.43 | 17,544 | 17,871 `[..., 29.9k]` |
| 2 | 100 | 554,663.0 | 1,179.4 | 3,504 | 7,108 | 2,964 | 2.51 | 1.48 | 0.33 | −146.96 | −146.57 | 0.38 | 20,958 | 20,958 `[..., 32.6k]` |
| 3 | 112 | 554,663.0 | **1,229.4** | 3,143 | 6,911 | **2,917** | 2.37 | **1.46** | **0.28** | −146.46 | −146.14 | 0.32 | 18,566 | 19,887 `[..., 35.1k]` |
| **4** | **124** | 554,663.0 | **38.1** | 1,809 | 5,355 | **6,667** | **174.8** | **3.33** | **0.87** | −147.03 | **−145.29** | 0.46 | 20,982 | 20,973 `[..., 36.1k]` |
| 5 | 136 | 553,257.8 | **35.7** | 1,806 | 5,180 | **4,234** | **118.5** | **2.12** | **0.72** | −146.92 | **−145.57** | 0.55 | 21,180 | 22,458 `[..., 39.1k]` |
| **6** | **148** | 553,257.8 | **35.4** | 1,632 *(true: **1,993**)* | 4,715 *(true: **6,394**)* | **4,101** | **115.9** | **2.05** | **0.70** | **−146.89** | **−145.72** | **0.47** | 22,421 | 23,146 **`[14.3k, 46.7k]`** |

**What actually happened at Round 4 (`N = 124`) is a textbook unregularized-MLE phase transition:**
1. **Exact pinning to the variance floor:** Reproducing the `N = 148` fit in memory gives `gp.likelihood.noise = 0.00010000` (pinned to 8 decimal places at `GreaterThan(1e-4)`), `outputscale = 0.7506`, and `ConstantMean m0 = +1.418016` (standardized). That floor translates identically to $\sigma_{\chi^2}(1\text{k}) = 30 \cdot g_{\rm std} = 30 \times 1.17942 = \mathbf{35.38}$.
2. **Pure MC-noise interpolation:** With noise forced 17× below the true basin MC noise ($\sigma_{\rm MC} \approx 592$ from our linear basin GP and `med(|Δdy|)/√2 = 1,221` from `dist_u < 0.12` pairs), the GP shrinks ARD lengthscales (`ml = 0.163`, `q = 0.249`, `u = 0.310`, `m-bh = 0.365`) to **interpolate noisy training points**:
   - **In-sample RMSE (`dy < 10k`) = `9.87`** (`max |err| = 36.6`, `pred(y_min) = 4.46`), whereas **TRUE exact LOO RMSE (`dy < 10k`) = `1,993.1`** — a **202×** generalization gap!
   - Between training points, short lengthscales cause latent variance to snap back toward the prior outputscale, so **`median_basin_epi_dy` MORE THAN DOUBLED** from Round 3 (`2,917`) to Round 4 (`6,667`) and remains **`4,101` (`2.05 T`)** at `N = 148` — **worse than at `N = 76` (`3,509`)**!
3. **Posterior corruption quantified directly on `surrogate_posterior_current.npz` (`N = 148`):**
   - `max_param_epi_to_stat = 0.70` (`u-stars`: `0.70`, `p-stars`: `0.52`, `ml`: `0.49`, `q-stars`: `0.48`, `m-bh`: `0.47`) — GP epistemic error is **50–70% as large as the statistical posterior width** (not converged; `converged_streak = 0`).
   - **Marginalized cloud ESS collapsed to `70.7 / 512 (13.8%)`** (`max(w_marg) = 8.96%`, top 5 particles = `19.0%`)! Because `med_epi = 4,101 > 2T`, GP function draws swing `log_r = -0.5*(dy_draw - dy_mean)/T` wildly, inflating `M_BH` `marg_phys_q84` from `36.3k -> 46.7k` (`+29%`), shifting `q` median from `0.466 -> 0.432`, shifting `fM_sBH` median from `1.284 -> 1.098`, and opening a **`+1.17` nat gap** between `logZ_abs = -146.89` and `logZ_marg_abs = -145.72` (up to `+1.74` nats at Round 4!).
   - **`u-stars` prior-boundary pileup:** **`39.3%`** of posterior weight sits within the top `5%` of the `[0.95, 0.9999]` prior bound (`mscale-sbh`: `5.9%` at hi, `rscale-sbh`: `6.0%` at lo).
   - **Low-resolution `pocoMC` instability on the spiky `M0` surface:** Running `M0` with the same `n_effective=256` at `seed=42` vs saved Round 6 (`seed=144`) shifted `M_BH` median from `22.4k` to `26.8k` (`+20%`) and `logZ_abs` from `-146.89 ± 0.07` to `-146.20 ± 0.44`!
   - **Unexplained `escape_feasibility` tail anomaly:** Evaluating `config_turbo_v3.yaml`'s `EscapeFeasibility` on the saved `surrogate_posterior_current.npz` samples shows **`2.75%` of samples fall below `log_p_propose = -3.783`, down to `min(log_p_esc) = -7.422`** (contradicting a strict `escape_mode="hard"` cut with the same surrogate; SSH ControlMaster dropped before our 1-second `logl - ll_gp` disambiguation check — must verify whether the live run used `escape_mode="prior"` or if `EscapeFeasibility.setup()` is non-deterministic across rebuilds!).

### 1.2 Is the `N = 69` Basin Bias Gone at `N = 148`?

**NO — it is MASKED inside the `basin_10k` aggregate by opposite-sign cancellation, and STILL SEVERE at the actual posterior peak (`dy < 5k`)!**

Stratified LOO diagnostics at `N = 148` (`loo_diagnostics.json` vs TRUE exact LOO with `ConstantMean m0 = +1.418` + `ddof=1`):

| `true_dy` Sub-bin | $n$ | Buggy RMSE | Buggy Bias | Buggy `z_g` mean / std | **TRUE RMSE** | **TRUE `z_g` mean / std** | `|z| > 2` (buggy) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`[0, 2,000)`** *(peak!)* | 4 | 2,815 | **+2,138** | **+1.970** / 1.427 | **2,643** | **+1.907** / 1.381 | **50.0%** |
| **`[2,000, 5,000)`** | 19 | 1,465 | **+1,023** | **+0.773** / 0.912 | *(b5k: 1,844)* | *(b5k: **+0.96** / 1.12)* | 10.5% |
| `[5,000, 10,000)` | 38 | 1,539 | −735 | −0.381 / 0.809 | — | — | 0.0% |
| **Aggregate `<10k`** | **61** | **1,632** | — | +0.132 / 1.146 | **1,993 (+22%)** | +0.141 / 1.146 | — |
| **Aggregate `<30k`** | **108** | **4,715** | — | +0.044 / 1.010 | **6,394 (+36%)** | +0.080 / 1.020 | — |
| `[100k, ∞)` *(wall)* | 21 | 216,875 | −142,637 | −1.173 / 0.762 | — | −0.468 / 0.456 | 14.3% |

- **Every single one of the top 12 lowest-$\chi^2$ models (`dy <= 3,220`)** has positive LOO error (`pred_dy > true_dy`), with the global minimum (`idx 126`, `dy = 0`) LOO-predicted at **`+3,183 ± 1,249` (`z_g = +3.95`; true LOO `+3,059`, `z = +3.84`)** and 3rd best (`idx 146`, `dy = 1,446`) at `+6,035 ± 2,662` (`z_g = +2.56`).
- The *in-sample* `N=69` flat floor (`dy_pred >= 4,683`) DID drop (`min_dy_post = 534` in `surrogate_posterior_current.npz`), **only because noise collapsed to `35.4`**, trading over-smoothing for interpolation bias + `2.05 T` epistemic blow-up.

### 1.3 Direct In-Memory Surrogate Ablation on `N = 148` (Challenges `LOCAL_AUDIT_REPORT.md`!)

We refit 4 surrogate families on the exact `N = 148` data and ran `pocoMC` (`T = 2000`, `seed = 42`, `n_eff = 256`, `64` draws, `512` cloud) directly on `astro-node-11`:

| Surrogate Model | Inferred $\sigma_{\chi^2}$ | TRUE LOO `b2k` `z_mean` | TRUE LOO `b10k` RMSE | TRUE LOO `b30k` RMSE | `in@ymin` | `loo@ymin` (`z`) | `M_BH` meanGP `[q16, q84]` | `M_BH` marg `[q16, q84]` | `logZ_abs` / `marg` | `ESS(w_marg)` |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| **M0: Prod un-priored `log1p(2k)`** | **35.4** *(floor)* | **+1.91** | 1,993 | 6,394 | 4.5 | 3,059 (`+3.84`) | 26.8k `[17.9k, 41.1k]` | 26.6k `[16.1k, 44.7k]` | −146.20 / −144.84 | 91.4 / 512 |
| **M1: BoTorch default-prior `log1p(2k)`** | 208.3 | **+1.81** | 1,900 | 6,869 | 179.4 | 2,529 (`+3.82`) | 30.6k `[20.4k, 45.1k]` | 30.5k `[20.2k, 47.8k]` | −146.83 / −145.29 | 97.7 / 512 |
| **M2a: Het. `FixedNoise` `log1p(2k)`, $\sigma_{\rm MC}=300$** *(best MLL=+2.71)* | 300 (fixed) | **+1.85** | **1,840** | — | 731 | 2,737 | 25.5k `[17.3k, 40.3k]` | 29.1k `[19.9k, 53.3k]` | −146.45 / −144.85 | **41.0 / 512** |
| **M2b: Het. `FixedNoise` `log1p(2k)`, $\sigma_{\rm MC}=1000$** *(MLL=+1.65)* | 1,000 (fixed) | **+1.80** | 2,467 | — | **3,377** | 3,667 | 29.8k `[19.6k, 42.3k]` | 32.9k `[19.4k, 49.4k]` | −146.02 / −145.16 | 139.2 / 512 |
| **M3: Linear GP on `dy < 50k` (`n = 118`)** | **592.2** | **+0.20** | 1,986 | **3,094** | **234.5** | 2,552 (**`+1.31`**) | *(SSH dropped before `pocoMC`)* | — | — | — |

**Two critical findings that REFINE `LOCAL_AUDIT_REPORT.md`:**
1. **True Turbo v3 basin MC noise is `~592`, NOT `1,269`:** `M3` (unwarped Linear GP on `dy < 50k`) infers `sigma_chi2 = 592.2` (consistent with the `474.4` seed jitter in `tier3b_eim_summary.json`), and `M2` profile-MLL peaks at `sig_mc <= 500`, monotonically dropping as `sig_mc` increases to `1,000–2,000`. The early `N=76` `1,269` estimate was inflated by sparse-basin lack-of-fit + `log1p` misspecification.
2. **Simply switching to `FixedNoiseGP` in `log1p(dy / 2000)` does NOT cure the basin bias!** Because `ConstantMean m0 = +1.418` pulls `g`-space toward `dy_prior = 2000 * expm1(3.96) = 103,000`, `M2b` (`sig_mc = 1000`) shrinks `in@ymin` all the way up to `3,377` with `b2k z = +1.80`! Conversely, **Linear GP on `dy < 50k` (`M3`)** cuts `basin_30k` LOO RMSE by **2.1×** (`6,394 -> 3,094`) and achieves near-textbook calibration across every sub-bin (`b2k: z = +0.20/1.12`, `b10k: +0.19/0.85`, `b30k: +0.12/0.92`, `all<50k: -0.04/1.06`)!
3. **Surrogate-choice sensitivity is already `~20%` (`~0.5σ`) on `M_BH` and `0.8–1.6` nats on `logZ`:** Across `M0..M2b` (all at `T=2000`, `escape_mode="hard"`), median `M_BH` swings from **`22.4k` (saved R6) to `30.6k` (`M1`) / `32.9k` (`M2b marg`)**, `q` swings `0.394–0.487`, and `fM_sBH` swings `0.88–1.28`. This proves the surrogate error is **NOT** negligible compared to the quoted statistical intervals!
4. **Even at `N = 148`, bulk kinematics alone do NOT lock in the lower IMBH bound:** `M2a` with `escape_mode="off"` gives `M_BH = 18.9k [8.9k, 33.5k]` (`marg: 15.4k [6.5k, 33.9k]`), vs `26.5k [19.0k, 40.2k]` with `escape_mode="prior"`.

---

## 2. Dataset Leverage & Uniform Tempering `T = 2000`

### 2.1 Verified Kinematic Budget (`007_001`)

| Dataset | Apertures | Bins/ap | $N_{\rm obs}$ rows | $\chi^2$ | $\chi^2 / N_{\rm obs}$ | Share of $\chi^2_{\rm kin}$ | Weight of $\Delta\chi^2 = 300$ at $T = 2000$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| HST PM | 1,406 | 529 (23×23) | 743,774 | 488,927 | 0.657 | **88.1%** | $\Delta\log\mathcal{L} = 0.075$ |
| Gaia DR4 PM | 69 | 729 (27×27) | 50,301 | 59,355 | 1.180 | **10.7%** | $\Delta\log\mathcal{L} = 0.075$ |
| MUSE LOSVD | 166 | 21 | 3,486 | 4,079 | 1.170 | **0.74%** | $\Delta\log\mathcal{L} = 0.075$ |
| LVM GH | 107 | 2 (`107` active $v$) | 214 (107) | 1,729 | 8.08 (**16.2** active) | **0.31%** | $\Delta\log\mathcal{L} = 0.075$ |
| Gaia DR4 RVS | 18 | 19 | 342 | 1,559 | 4.558 | **0.28%** | $\Delta\log\mathcal{L} = 0.075$ |
| **Total** | **1,766** | — | **798,117** | **554,663** | **0.695** | **100%** | vdB09 $\sqrt{2 N_{\rm obs}} = \mathbf{1,263.4}$ |

### 2.2 How an ApJ/MNRAS Statistical Referee Will Attack Uniform `T = 2000`

**Verdict on publishability of uniform `T = 2000`: NOT publishable as a "calibrated 5-dataset Bayesian posterior" or for Bayes-factor model selection (`ΔlogZ`).** Only defensible as an explicitly labeled **HST+Gaia PM-dominated conservative pseudo-posterior** with full $T$-sensitivity bounds.

Four specific referee attacks you will face:
1. **Effective erasure of all 3 LOS datasets (`1.33%` share):** Dividing $\chi^2_{\rm kin}$ by $2 T = 4000$ makes a massive $\Delta\chi^2 = 300$ improvement in LVM (107 rotation bins, `~17σ`) worth **`ΔlogL = 0.075`** (`e^{0.075} = 1.078` likelihood ratio — completely invisible!). Even the entire `1,729` LVM $\chi^2$ contributes only `0.43` nats. Claiming a "joint 5-dataset Schwarzschild posterior" when MUSE+LVM+RVS have `<1.4%` leverage is statistically misleading.
2. **Unjustified `3.4×` inflation above measured basin MC noise (`592`) and `1.58×` above vdB09 (`1,263`):** $\chi^2_{\rm red} = 0.695$ provides zero justification for `T = 2000`. Pixel correlations in `23×23` HST PM histograms (`529` bins driven by `~10–20` effective velocity modes) motivate $T_{\rm HST} \sim 25\text{–}60$, not `2000`. Meanwhile `T = 2000` directly controls credible widths (`M2a` at `T=2000` gives `M_BH = 25.5k [17.3k, 40.3k]` vs `T=1000` giving `23.0k [16.2k, 34.4k]`, a `21%` width contraction).
3. **Invalid Bayes factors (`ΔlogZ`):** Under power-tempering $\mathcal{L}^{1/T}$, $\Delta\log Z$ scales nearly linearly with $1/T$ (`logZ_abs` jumps from `-146.5` at `T=2000` to `-286.8` at `T=1000`). You cannot quote Kass–Raftery Bayes-factor thresholds (`ΔlogZ > 5`) when $T$ is a heuristic global knob.
4. **Inconsistent tempering between bulk kinematics (`T_kin = 2000`) and fast stars (`T_esc = 1`):** Under `escape_mode="prior"`, changing `T_kin` arbitrarily shifts the relative weight between bulk kinematics and the 10–12 individual fast stars!

### 2.3 Principled Statistical Alternatives

1. **Per-Dataset Composite Tempered Likelihood (Gold Standard):**
   $$\log \mathcal{L}_{\rm eff}(\theta) = -\frac{1}{2}\sum_{d=1}^{5} \frac{\chi^2_d(\theta)}{T_d} + \log P_{\rm bound}(\theta)$$
   where each $T_d$ reflects dataset $d$'s own correlation / effective $N_{{\rm eff},d}$ and $\chi^2_{{\rm red},d}$ (or replica variance $\sigma_{{\rm MC},d}$): e.g., $T_{\rm HST} \sim \max(\text{vdB09}_{\rm eff}, \sigma_{\rm MC,HST}) \sim 500\text{–}1200$, $T_{\rm Gaia} \sim 100\text{–}300$, $T_{\rm MUSE} \sim 15\text{–}40$, $T_{\rm LVM} \approx \chi^2_{\rm red,LVM} \approx 16\text{–}25$, $T_{\rm RVS} \sim 10\text{–}25$.
   - *Practical note:* Re-evaluating per-dataset $\chi^2_d$ from existing weight solves tests sensitivity immediately; to let LOS datasets actually steer the orbit weights, **re-solve NNLS offline** on existing `orblib`s with dataset weights $w_d = 1/\sqrt{T_d}$ (`~5–10 min/model`, zero orbit re-integration!).
2. **Principled Surrogate Architecture:** Replace un-priored `log1p(dy/2000)` with **Linear GP on the basin (`dy < 50k`, BoTorch default priors)** paired with a wide-scale wall guard (`log1p(s0 = 15,000)` + empirical heteroscedastic noise $\sigma_g = \sigma_{\rm MC}/(s_0 + dy)$ outside `dy > 40k`), so `sigma_MC` is inferred honestly (`~592`), `b2k` bias vanishes (`z = +0.20`), and `b30k` LOO drops `2.1×`.
3. **Soft Bayesian `log P_bound` (`escape_mode="prior"`)** (with 3D LOS marginalization + Milky Way tidal truncation $r_t \approx 2800''$ and Goold+26 rescaled to `D = 5.494 kpc`): Verified at `N=148` to cut `pocoMC` `logZ_stat_err` in half (`0.21 -> 0.10`) while removing the unphysical `2σ` cliff.
4. **True IID / QMC Phase-4 Verification Batch:** Replace greedy farthest-point selection (`_farthest_pick`) in `select_verification_batch` with IID or QMC-stratified draws from the surrogate posterior $q(\theta)$ so `ESS_IS` and importance-reweighted parameter/evidence corrections are mathematically unbiased (target `ESS_IS / N_verify >= 0.50` for `N_verify = 24–36`).

---

## 3. Mixed Legacy (`iter 0..5`) + Turbo (`iter 6..14`) Rows in `all_models.ecsv` (`N = 154`)

Verified directly on `$W/dr4std/grid/NGC5139_output/all_models.ecsv` (`N = 154` completed: `52` Legacy in `iter 0..5`, `102` Turbo in `iter 6..14`; `chi2_ext_added == 0.0` for all `148` finite rows, `12` rows `NaN`).

**Spatial-overlap caveat (crucial for interpreting statistical power):** Legacy (`iter 0..5`, Sobol + early BO) and Turbo (`iter 6..14`, BAPE basin) are nearly disjoint in `[0, 1]^7`:
- Minimum Euclidean distance between ANY Legacy row and ANY Turbo row is **`dist_u = 0.2469`**!
- Legacy has only **`n = 5`** models with `dy < 15k` (`min dy = 8,926`, `med = 60,626`), vs Turbo's `85` (`min = 0`, `med = 8,067`).

**Exact Nonlinear GP-GLS Offset Test** (fitting a Matérn-5/2 ARD GP jointly with intercept + binary indicator $z = \mathbb{I}(\text{iter} \ge 6)$, computing exact generalized least squares $\hat\delta = (H^\top K_y^{-1} H)^{-1} H^\top K_y^{-1} y$):

| Quantity & Subset | $n$ ($n_L$ / $n_T$) | GP $\hat\sigma$ | **GP-GLS Offset (Turbo − Legacy)** | $z$-stat | $p$-value |
|---|---:|---:|---:|---:|---:|
| **`kinchi2` (`dy < 35k`)** | 116 (16 / 100) | 595.1 | **`+1,117 ± 1,952`** | `+0.57` | **`0.567`** |
| **`kinchi2` (`dy < 60k`)** | 128 (26 / 102) | 637.1 | **`−1,389 ± 2,312`** | `−0.60` | **`0.548`** |
| **`kinchi2` (`log1p`, all `N=154`)** | 154 (52 / 102) | 0.10 | **`+0.03 ± 0.24`** | `+0.14` | **`0.888`** |
| `mass_chi2 = chi2 − kinchi2` (`dy < 35k`) | 116 (16 / 100) | 1,374.0 | **`−3,782 ± 2,122`** | `−1.78` | `0.075` |
| `mass_chi2 = chi2 − kinchi2` (`dy < 60k`) | 128 (26 / 102) | 1,182.5 | **`−5,565 ± 2,740`** | `−2.03` | **`0.042`** |
| `mass_chi2 = chi2 − kinchi2` (all `N=154`) | 154 (52 / 102) | 1,280.0 | **`−3,988 ± 2,538`** | `−1.57` | `0.116` |

*(Quadratic OLS also confirmed zero `kinchi2` offset: `−507 ± 2,514`, `p = 0.84` on `dy < 35k`; naive OLS inflated `mass_chi2` to `−33k` due to nonlinear parameter curvature, which GP-GLS resolved down to `−3.8k to −5.6k`.)*

**Conclusion on Legacy + Turbo mixing:**
- **`kinchi2` (used by the GP):** **No statistically detectable offset** (`|z| <= 0.60`, `p >= 0.55`). Safe to retain all `154` rows **subject to one caveat**: because of the `0.247` spatial gap, observational regression only has power to rule out offsets `≳ 4,000` (`2σ`). A **1-model direct same-parset Legacy vs Turbo parity run** (e.g., on `007_001` or `iter 5` best) is still required to certify `< 500` equivalence.
- **`mass_chi2 = chi2 - kinchi2`:** Shows a **marginal `1.6–2.0σ` (`−3,800` to `−5,600`) lower mass $\chi^2$ in Turbo** — plausibly from switching ADMM from `float32` (`config.yaml`) to `gram_syrk_dtype: float64` + `admm_precision: float64` (`config_turbo_v3.yaml`). Do **NOT** mix Legacy + Turbo if fitting `--which-chi2 chi2` without verifying this shift!

---

## 4. Verified Code Bugs & Exact Surgical Fix List (`active_gp_inference.py`)

Every bug claimed in `LOCAL_AUDIT_REPORT.md` was verified line-by-line, **plus 4 additional bugs/flaws** discovered directly in the source:

| # | Severity | Lines | Verified Bug & Measured Impact | Exact Surgical Fix |
|---:|:---:|---|---|---|
| **1** | **CRITICAL** | `380–384` | **Un-priored `GaussianLikelihood(GreaterThan(1e-4))` + un-priored `ScaleKernel(MaternKernel)`** strips BoTorch's default priors -> MLE collapses `noise` to `1e-4` (`35.38`), causing 202× train/LOO gap, `2×` `med_epi` blow-up (`4,101`), `ESS_wm = 13.8%`. | Remove custom un-priored `cov`/`lik` overrides; use default BoTorch priors **and** either (a) basin `Linear GP` (`dy < 50k`) with wide-`log1p` wall guard, or (b) `log1p(s0 = 15,000)` + heteroscedastic `train_Yvar = (sigma_mc / (s0 + dy))**2 + 0.005**2` with profiled/empirical `sigma_mc ~ 600`. |
| **2** | **HIGH** *(upgraded from "minor"!)* | `374, 389, 401, 411, 414, 578` | **`_compute_analytic_loo` ignores `ConstantMean` (`m0 = +1.418`) AND uses `ddof=0` vs `Standardize(m=1)` `ddof=1`.** Under-reports `basin_10k` LOO by **22%** (`1,632` vs **`1,993`**), `basin_30k` by **36%** (`4,715` vs **`6,394`**), `max |err| = 94,213`! | Read `ot = gp.outcome_transform; self.g_mean = float(ot.means.item()); self.g_std = float(ot.stdvs.item())`, `m0 = float(gp.mean_module.constant.item())`, and compute `alpha = Ky_inv @ (g_std_vec - m0)`. |
| **3** | **HIGH** | `168–169, 280–284` | **`escape_mode="auto"` defaults to `"hard"`** (binary `2σ` cliff, doubles `pocoMC` `logZ_stat_err` `0.10 -> 0.21`, biases `M_BH` `q16` down by `~10–28%`). Also `config_turbo_v3.yaml` uses legacy Häberle+24 `fast_stars.ecsv`, not Goold+26. | Default `"auto"` to `"prior"` (soft Bayesian `log P_bound`) with 3D-marginalized, tidally truncated Goold+26 fast stars (`D = 5.494 kpc`); ensure `extra_log_prior` is always passed into BAPE (`line 1420`). |
| **4** | **HIGH** | `1332–1338` | **`epi_ok` uses `or` instead of `and`** (`epi_to_temp <= 0.40 or epi_to_noise <= 0.40`), permitting false convergence under noise collapse or noise inflation; `logz_ok` ignores `logZ_epi_std` and `|logZ_marg - logZ|`. | Require `(epi_to_temp_ratio <= 0.40) and (max_param_epi_to_stat <= 0.25) and (logZ_epi_std <= 0.25) and (noise_var > 2 * noise_floor)`. |
| **5** | **MEDIUM** | `684, 687–688, 698–702` | **`rng.choice(..., replace=False, p=w)`** on `40%` of samples distorts cloud probabilities (Wallenius bias) while treating cloud as IID; calls `predict_dy` twice identically (`687–688`); does not track `ESS(w_marg)` (which collapsed to `13.8%`!). | Switch to `replace=True` (or systematic stratified resampling), set `n_epistemic_cloud >= 1024`, remove duplicate `predict_dy`, and save/gate on `ess_w_marg`. |
| **6** | **MEDIUM** *(NEW)* | `1098–1146, 1532–1537` | **Phase-4 `select_verification_batch` uses greedy farthest-point sampling (`_farthest_pick`)** then computes naive `is_ess` assuming IID draws from $q(\theta)$ — **statistically biased IS estimator**! | Draw Phase-4 verification points IID (or CDF-stratified QMC without farthest-point distortion) from $q(\theta)$ for valid unbiased IS ESS & `logZ` correction (keep optional farthest-point diagnostics separate). |
| **7** | **MEDIUM** *(NEW)* | `1525` | **Phase-4 clamps `ver_true_dy` at `0.0`** (`gp.fwd(np.maximum(ver_true_dy, 0.0))`), silently corrupting `oos_z_g_mean/std` whenever a verification point improves on `y_min_pre`. | Allow `gp.fwd` to evaluate `log1p(dy / s0)` for `dy > -s0` (or compute `z_g` using `y_min_post` / linear space without clamping). |
| **8** | **LOW–MED** | `1170–1189, 1291, 1448, 1689–1692` | `_save_posterior_npz` and `--dry-run` `inference_summary.json` omit `y_min`, `logZ_abs`, and `logZ_marg_abs`; Phase-2 `n_effective = 256` showed `±20%` `M_BH` / `0.69` nat `logZ` seed noise on spiky `M0`. | Save `y_min`, `logZ_abs`, `logZ_marg_abs`, `ess_w_marg` in all `.npz` and `.json` outputs; raise `pocoMC` to `n_effective >= 512` (Phase 2) and `>= 1024` (Phase 3/final). |

---

## Ranked Action List (Exact Execution Order)

1. **[P0 — Offline, 0 orbit runs] Fix Bugs #1–#8 in `active_gp_inference.py` and re-fit the `N = 154+` surrogate offline:**
   - Benchmark **Basin Linear GP (`dy < 50k`, wall-guarded)** vs **`log1p(s0 = 15,000)` + heteroscedastic `sigma_MC ~ 600`** on all completed `all_models.ecsv` rows using **corrected exact LOO** (`ConstantMean` + `ddof=1`).
   - Run high-res `pocoMC` (`n_effective = 1024`, `n_total = 4096`, `n_epistemic_cloud = 1024`, `replace = True`) and verify `max_param_epi_to_stat <= 0.25`, `ESS(w_marg) >= 50%`, and seed stability `< 0.05σ`.
2. **[P0 — Offline, 10 min] Diagnose the `2.75%` `log_p_esc < -3.783` anomaly in `surrogate_posterior_current.npz` and switch to soft Bayesian `escape_mode="prior"`** with Goold+26 (rescaled to `D = 5.494 kpc`), 3D LOS marginalization, and Milky Way tidal truncation (`r_t = 2800"`).
3. **[P1 — 1 cluster model, ~15 min] Direct same-parset Legacy vs Turbo v3 parity test:** Re-run `007_001` (or best `iter 5` model) under Legacy vs Turbo v3 to certify `|Δkinchi2| < 500` and explain the marginal `−3.8k to −5.6k` `mass_chi2` shift.
4. **[P1 — 24 cluster models, ~5 h] Run true IID Phase-4 out-of-sample verification** on the refitted surrogate (`N_verify = 24`, no farthest-point distortion) and require `oos_z_g_std ∈ [0.8, 1.3]`, `|oos_z_g_mean| < 0.3`, and unbiased `ESS_IS >= 12/24 (50%)` before folding into the final Paper 1 GP.
5. **[P1 — Paper 1 Statistical Framing / Optional Offline NNLS Re-solve] Resolve the uniform `T = 2000` dataset-leverage vulnerability:**
   - *Minimum publishable bar:* Explicitly disclose `88.1%` HST PM + `10.7%` Gaia PM leverage, treat MUSE/LVM/RVS as external consistency checks, report posterior sensitivity across $T \in \{600, 1263, 2000, 4000\}$, and do NOT claim calibrated `ΔlogZ` Bayes factors from arbitrary `T`.
   - *Gold-standard bar (if claiming joint 5-dataset constraints):* Re-solve NNLS offline on existing `orblib`s using per-dataset weights $w_d = 1/\sqrt{T_d}$ (`T_HST`, `T_Gaia`, `T_MUSE`, `T_LVM`, `T_RVS`) so LOS datasets genuinely enter the posterior.
