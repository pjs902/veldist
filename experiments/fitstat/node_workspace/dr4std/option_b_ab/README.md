# Option-B Mass-Segregation A/B Test (`dr4std/option_b_ab/`)

Decisive 18-model A/B test (rule A4) to decide whether Grid v3 stays **7-D** (`alpha_seg = 0`, constant M/L + explicit sBH/IMBH) or expands to **8-D** (`alpha_seg in [0, 1.5]`).

## Design (18 models = 2 anchors × 3 α × 3 ml)
- **Anchor 1 (`G1_012_002`):** production grid best (`M_BH = 16.5k`, `mscale = 1.97`, `rscale = 0.55`, `ml_0 = 2.91`).
- **Anchor 2 (`G2_007_001_lowM`):** low-`M_BH` best (`M_BH = 3.2k`, `mscale = 1.96`, `rscale = 0.72`, `ml_0 = 2.91`, sBH at old prior ceiling).
- **Grid per anchor:** `alpha_seg in {0.0, 0.5, 1.0}` × 3 `ml` values centred on `ml_c(alpha) = ml_0 / (1 + 0.10 * alpha)` with step `±0.16`, bracketing both constant total mass and constant core M/L.
- **Code & solver:** `$W/dynamite-prod` (`feature/production`), `ridge_mode: pearson_kl_mrad`, `admm_rho: 0.3`, `admm_polish_gap: 1e-6`, default `ridge_kl_lambda: 10.0` and `intrinsic_mass_mode: legacy` (override via `--kl-lambda` / `--intrinsic-mass-mode` if Track 1 updates them). No dataset weights, no DM, PSF = 0, no escape cut.

## Pre-registered decision rule (`sigma_mc ~ 250`, `sigma_Delta = sqrt(2)*250 ~ 354`, `kappa ~ 6`)
Let `Delta_chi2(g, alpha) = min_{ml} kinchi2(g, 0, ml) - min_{ml} kinchi2(g, alpha, ml)`.
- **ADOPT (8-D, `alpha_seg in [0, 1.5]`):** `max Delta_chi2 >= 1000` at **both** anchors (or `>= 1500` at one with `>= 0` at the other), winning `ml*(alpha)` interior and within `±10%` of mass conservation, and improvement NOT driven solely by Gaia diagonal `chi2`. Requires Track 2's escape-potential Option-B fix before Grid v3 launch.
- **REJECT (keep 7-D, `alpha_seg = 0`):** `max Delta_chi2 < 1000` at both anchors, or improving one degrades the other by `> 500`, or gain comes purely from Gaia diagonal `chi2`.
- **AMBIGUOUS:** `[500, 1000]` consistently at both anchors → user review.

## Footprint
- 18 models on 64 cores (`~75 GB` peak RSS, `~200 GB` disk): `~3.8–4.5 h` wall with DOP853 (`~2.5–3.0 h` with DPRKN8).
