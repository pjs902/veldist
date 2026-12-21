# 09 Dark-remnant profile choices for the Option-B alternative (2026-12-20)

Scripts and outputs: `experiments/fitstat/imbh_diag/dark_profiles/` (`pf_limepy_forward.py`, `compare_profiles.py`, `make_mge.py`, `dark_profiles.json`, `pf_limepy_profiles.npz`, three `mge_*_unit1e5.ecsv`). Nothing in the phaseflow-limepy repo or the node was modified. Enclosed masses are 3D, spherical, D = 5.494 kpc (0.02663 pc/arcsec).

## 1. Provenance

**mge_seg_limepy_d017.ecsv is not a dark-remnant (sBH) profile.** It is the non-BH, multi-mass LIMEPY mass-segregation excess over the luminous MGE (WD, NS and rebalanced MS species, f_BH = 0), in Lsun-equivalent units (mass = ml * alpha_seg * I).

- Script: `experiments/fitstat/node_workspace/dr4std/option_b_ml/build_option_b_mge.py` (sha256 eb2960ed...). Node copy: `.../veldist-fitstat/dr4std/option_b_ml/`, written 2026-12-17 13:10.
- Two different files share the name.
  - **Old** (md5 c4e62bb9..., 836 B, 4 Gaussians, r_t = 3630", node 2026-12-16 05:40): in `dr4std/grid_v2/input`, `grid_v2_bench`, `ab_proto/p4_a`, local `experiments/fitstat/inference/grid_v2_figs/`.
  - **New** (md5 60320b81..., 1687 B, 6 Gaussians sigma = 289-1066", r_t = 3121" = 83.1 pc): in `dr4std/grid_v3/input`, `option_b_ab/input`, `option_b_ml`; local `node_workspace/dr4std/option_b_ml/` and `docs/imbh-diagnosis-2026-12-20/scripts/03/`. No copy under `/Users/pesmith/research/omegaCen`.
- LIMEPY fit: delta = 0.17, phi0 = 4.469, g = 1.516, r_h = 11.34 pc. Fitted to the circularised luminous SB over 5-2000" (rms 0.0306 dex). The mass bins are 12 MS + 3 WD (0.56, 0.72, 1.05 Msun) + 1 NS (1.4 Msun, 10% retained), with f_BH = 0 and a broken power-law IMF. Remnant fractions are not stored in the ECSV. eta(30") = 0.056 and eta(287") = 0.033; the observed values are 0.088 and 0.049. The excess is 17.29% of M_lum.
- Outcome: Grid v3 test A4 (docs/handover-2026-12-16/26) gave REJECT_KEEP_7D. alpha_seg = 1 was +766 / +809 worse than alpha_seg = 0. d017 is not in any Grid v4 model.

**mge_dark_cored.ecsv** (`experiments/fitstat/paper1_grid_v3/data/`): header "r_c = 45", r_cut = 220", unit mass 1e5 Msun, D = 5494 pc". It is 3 Gaussians (sigma = 30, 75, 115"). It was added to git on 2026-12-20 (commit 4a77bc1). I found no generating script locally or in `dr4std/grid_v4_exact`, so the profile is hand-built (an ad hoc cored, truncated shape, not a limepy fit). I did not search the whole node.

**mge_sbh_cmc5e3.ecsv**: from `mge_cmc5e3_dark_remnants_compact.txt` (CMC, sBH only), 11 Gaussians, made at 5.43 kpc. Total 4.68e4 Msun, which I recomputed.

## 2. phaseflow-limepy (HEAD 74b5f64, 2026-12-17; handoff_2026-12-17.md)

- Production model: multi-mass limepy, 15 species (9 MS, 2 WD, 1 NS, 3 BH), `bw_kha` cusp (u_sat = 1.80, hand-set, not calibrated on PhaseFlow). D = 5.43 kpc, delta = 0.49.
- Results are profile likelihoods in M_bh (`results/profiles_2026-12-17_converged/real_omega_cen.npz`). Peak 20,000 Msun; 95% interval 15.3-25.9k; Delta lnL(0) = -25.3. Without the 6 fast stars: peak 15k, interval 5.0-17.7k.
- **Not final.** Decision D1 (40-mock coverage) has not passed. The cov40 results are untracked and unsummarised.
- No saved rho(r) or M(<r) in the archives. I re-evaluated the scf solver once per grid point (`joint_x` at M_bh = 0, 8.2k, 20k, 30k; all converged). It returns per-species rho_j and M_j(<r).
- Dark mass at M_bh = 0 / 20k (Msun): sBH 4.13e5 / 3.87e5 (12.8% / 12.1% of M = 3.2e6); NS 1.9e4; WD 1.27e6.
  - **The WD fraction (39% of the cluster mass) looks high. I did not check the ssptools evolved-MF inputs.**
  - Only the sBH component is the analogue of Option A/B.
- The version is newer than d017 (12-16/17) and uses a different physical model (an IMBH-heated bw_kha cusp, and sBH fraction fitted to the HST mass function).

## 3. Enclosed masses [Msun]

| Profile | 5" | 10" | 30" | 100" | 300" |
|---|---|---|---|---|---|
| CMC-5e3 x1 (total 4.68e4) | 1.24e3 | 3.16e3 | 8.8e3 | 2.35e4 | 3.6e4 |
| **CMC-5e3, ms 6.52, rs 1.45** | 3.5e3 | 1.39e4 | 4.0e4 | 1.24e5 | 2.09e5 |
| mge_dark_cored x1 (1e5) | 93 | 728 | 1.52e4 | 8.3e4 | 1.0e5 |
| **dark_cored, Option A best (ms 2.53, rs 2.10)** | 26 | 204 | 5.2e3 | 1.03e5 | 2.3e5 |
| d017, ml 2.65, alpha = 1 | 0.4 | 3.2 | 87 | 3.2e3 | 6.9e4 |
| pf-limepy sBH, M_bh = 0 | 67 | 529 | 1.23e4 | 1.58e5 | 3.6e5 |
| **pf-limepy sBH, M_bh = 20k** | 1.64e3 | 3.5e3 | 1.6e4 | 1.23e5 | 3.2e5 |
| pf-limepy sBH, M_bh = 8.2k | 386 | 1.34e3 | 1.44e4 | 1.45e5 | 3.4e5 |
| pf-limepy WD+NS, M_bh = 20k | 61 | 244 | 3.4e3 | 6.7e4 | 5.0e5 |

The IMBH itself is excluded from every row. The d017 row uses ml = 2.65 (Grid v3 range 2.1-3.4); I did not use the Grid v4 best ml.

- d017 puts about 0 mass inside 30" (shell peak at 176"). It is a halo, not a cored sBH core. It is not a usable alternative.
- Option A at 5-30" is 3-20x below pf-limepy even with no IMBH (26 vs 67 at 5"; 5.2e3 vs 1.2e4 at 30"). At 100-300" it is within 0.65x-1.5x. Its shape is the pf (M_bh = 0) Plummer, with less mass at 30".
- CMC scaled (ms 6.52, rs 1.45) agrees with pf-limepy at M_bh = 20k at 100" (1.24e5 vs 1.23e5). It is 2x high at 5", 4x high at 10", 2.5x high at 30", and 0.65x at 300". The scaled CMC has a steeper cusp than pf-limepy.

## 4. Analytic prescription

Plummer: M(<r) = M r^3 / (r^2 + a^2)^(3/2), fitted in log M over 3-1000".

| Target | M_tot [Msun] | a ["] | rms [dex] |
|---|---|---|---|
| pf-limepy sBH, M_bh = 0 | 4.08e5 | 91.6 | 0.008 |
| Option A best (ms 2.53, rs 2.10) | 2.87e5 | 110 | 0.035 |
| pf-limepy sBH, M_bh = 20k | 2.0e5 | 35 | 0.36 (poor) |
| CMC scaled | 1.47e5 | 19 | 0.20 (poor) |

- A Plummer with a = 90-110" reproduces both pf-limepy at M_bh = 0 and Option A. The cusp profiles (CMC and pf at 20k) are not Plummer-like, because the IMBH-heated sBH cusp has an extra component inside about 30".
- I fitted the 3-parameter rho ~ (1 + r^2/a^2)^(-gamma/2). The CMC and pf-20k fits hit the lower bound gamma = 3.2 and stay poor (0.1-0.3 dex).
- MGEs (q = 0.9999, unit mass 1e5, I in Msun/pc^2, sigma in arcsec; M(<r) good to 0.1% over 1-2000" for the first two, but only to 78% somewhere in 1-2000" for the third; I did not locate where, probably outside 10-300" since the 5-300" table values match to 1%):
  - `mge_plummer_a92_unit1e5.ecsv`: Plummer, a = 92".
  - `mge_pf_sbh_mbh0_unit1e5.ecsv`: pf-limepy sBH, M_bh = 0 (ref mass 4.13e5, so mscale about 4.1).
  - `mge_pf_sbh_mbh20000_unit1e5.ecsv`: pf-limepy sBH, M_bh = 20k (ref mass 3.87e5, so mscale about 3.9). It has the cusp.
- The conventions match DYNAMITE: mass x mscale, sigma x rscale at fixed mass. The Plummer maps to rscale = a / 92".

## 5. Recommendation

1. Primary alternative: a cored Plummer (free M_tot and a, with a prior 60-130") or the `mge_pf_sbh_mbh0_unit1e5.ecsv` profile. Option A already approximates this, so the alternative is nearly Option A.
2. For the cusp: report both `mge_pf_sbh_mbh20000` and CMC scaled as the "IMBH-heated sBH" branch. They agree at 100".
3. Drop d017 as a dark-remnant alternative.
4. Report the IMBH mass for each profile separately. The sBH profile depends on the IMBH mass through the cusp, so these are not independent models.

## Not checked

- PhaseFlow snapshot truth (44 consistent runs); I did not compare against the N-body-like runs.
- bw_kha vs the c1_alg / adiabatic closures.
- The WD fraction.
- Distance rescaling (5.43 vs 5.494 kpc): I used physical pc at the model radii, which shifts arcsec by about 1%.
- The Grid v4 best ml for d017.
