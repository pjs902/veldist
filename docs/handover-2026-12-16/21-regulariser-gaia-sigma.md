# 21 — Regulariser audit, Gaia diagonal-vs-exact diagnosis, and σ_mc under KL (2026-12-17)

Owner: Track 1. Scope:
1. Scoring the saved `audit_reg` weights and verifying the reproduction gate (cf01 at M_BH = 100 M☉ vs 007_001 at 12.3k M☉, fixed geometry).
2. Certified primal-dual active-set solver for all 12 regulariser × mass-row variants (`audit_reg_fast.py`) — deciding mass rows (`prod` vs `fix1b`), λ under the rule in doc 11 §3, and whether quadratic KL biases Δχ²_IMBH.
3. Root-cause diagnosis of the Gaia PM diagonal-vs-exact χ² anomaly across the 6 production κ models, plus the same check on HST PM.
4. Re-solving the 16 `rerun_top` + grid top-5 orbit libraries under quadratic KL (`pearson_kl_mrad`, λ = 10, ρ = 0.3, `admm_polish_gap = 1e-6`) to measure σ_mc and check top-5 ranking stability.
5. Completing the 4 `ps_replicas` runs that failed on `--perturb -1e-6` argparse syntax.

Sign convention throughout: Δχ²_IMBH = χ²_kin(low M_BH = 100, cf01) − χ²_kin(high M_BH = 12.3k, 007_001), unweighted and unregularised (SB excluded), so **positive favours the IMBH**.

---

## Verdicts (summary)

| Question | Verdict | Key evidence |
|---|---|---|
| **Reproduction gate (Task 1)** | **PASS to +0.0 on both models** | `prod_col003`: cf01 = `549,182.6` (saved `549,182.6`, d = `+0.0`); 007_001 = `554,663.0` (saved `554,663.0`, d = `+0.0`). |
| **Missing cell `fix1b_col003` (Task 1)** | **Mass rows drive +5,359 of the −5,480 shift; regulariser moves Δχ² by only −35 on fix1b** | `prod_col003` Δ = `−5,480` (HST `−3,004`, reg `16.4k/22.7k`) → `fix1b_col003` Δ = `−121` (HST `+2,291`, reg `4.15k/4.25k`) → `fix1b_flat1` Δ = `−156` (HST `+2,244`, reg `48/48`). However, `fix1b` lets the 3D outer polar cap (`θ = 0–11°`) deviate by **17–18%** (vs **0.5–1.1%** under `prod`) and degrades SB RMS across all 5 datasets. |
| **Certified active-set solver (Task 2)** | **VALIDATED (7/7 synthetic + 3/3 on m701, 2/3 on cf01 so far); 43–116× faster than plain ADMM** | Synthetic vs Lawson–Hanson: `supp_symdiff = 0`, `max|dw| ≤ 1.2e-12`, `gap ≤ 3.7e-11`. Real `m701` vs plain ADMM: `supp_symdiff = 0` on all 3 (`prod_col003`, `fix1b_col003`, `fix1b_flat1`), `max|dw| ≤ 6.0e-9`, `|d_kinchi2| ≤ 0.001`, `gap ≤ 5.8e-14`; `fix1b_flat1` took **207 s vs 6.7 h** (116× speedup). **Solver finding for `pjs902/dynamite`:** exact 10-iter support-freeze (`array_equal(supp, last)`) stalled `cf01` `fix1b_flat1` when a single boundary orbit flickered; adding periodic polish retries every 250 iters fixes this (note for `feature/production`). |
| **Mass rows (`prod` vs `fix1b`) & λ rule / KL bias (Task 2)** | *Pending completion of `cf01_cert` and `prod_rad*` on `m701_cert` (running)* | `m701_cert` already certified 8/12 (`fix1b_rad1/10/100`: `525,471 / 525,480 / 525,648`, reg `18 / 178 / 1,496`, `gap ≤ 1.6e-14`). Full 12-variant table will be filled upon completion. |
| **Gaia PM +12.6k diag-vs-exact anomaly (Task 3)** | **REAL PROPERTY OF `veldist` MARGINAL ERROR MODEL (not a bug, not outer/tidal bins, not floor cells)** | 101% of `+12,598` (`004_004−016_010`) and 96% of `+9,915` (`007_001−016_010`) come from the **innermost 13 Gaia apertures `R = 350–700″`** (pack ends at `1,994.6″ < r_t`). 95% sits in non-floored mid-core (`+6,670`) + wing (`+5,282`) cells where `veldist` GP smoothing shrinks cell variance **10–43× below independent multinomial $h/N$**. Inner Gaia is 2× hotter (`ncorr_godambe` 25–58 vs 14 at >1000″), amplifying inner Gaia (`+429` exact) by **31.4× → `+13,485`** while outer Gaia (`−312` exact) is amplified only **4.8× → `−1,512`**, flipping total Gaia Δχ² (`r = −0.31`). Replacing cell errors with Pearson $\sqrt{h_{\rm mod}/N}$ gives **`r = +0.966`** across all 15 pairs; multinomial floor $\sqrt{\max(h_{\rm obs},1/N)/N}$ restores positive slope (`+0.96`, `r = +0.44`). **Proposed principled fix (for user decision):** floor exported `PM_2dhist_sigma` at $\sqrt{\max(h, 1/N)/N}$ in `veldist` (stays strictly inside veldist histograms + DYNAMITE χ²). |
| **HST PM check (Task 3)** | **Same wing variance shrinkage (`Nσ²/h = 0.020`), milder net effect (`slope = +4.83, r = +0.40`)** | Overall positive correlation with exact `-2 ln L`, though `004_004 − 016_010` flips sign (`−2,916` diag vs `+716` exact) due to outer-HST wing cells (`−13,982`). |
| **σ_mc under KL λ=10 (Task 4)** | *Running (`rerun_kl10_p1_n12`, `rerun_kl10_p2_n13`)* | First 2 solves optimal (`012_002_s4242`: `553,258 → 548,740`; `013_010_s4244`: `554,783 → 551,374`). |
| **Basin `ps_replicas` retry (Task 5)** | **Wave 1 DONE (`b012_s4244`, `b012_s4246`); Wave 2 running** | All 5 `012_002` M/L-perturbed replicas complete: d_kin = `+0.0, +448.8, +30.6, −78.7, +122.2` → **SD = `201.3`** (4 dof), confirming σ_mc ≈ 200 at the optimum. |

---

## 1. Task 1 — Saved `audit_reg` weights and reproduction gate

Scripts:
- `experiments/fitstat/node_workspace/audit_reg/score_saved.py`
- `experiments/fitstat/node_workspace/audit_reg/score_saved.sh`
- Node job `audreg_score_saved_n13` (exit 0, 2026-12-17 13:21 UTC); outputs `$W/audit_reg/saved/{cf01,m701}_saved_scorecard.json`.

Both models (`cf01`: `dr4std/counterfactuals/batch_d5494/NGC5139_output/models/orblib_000_000/ml02.91`, M_BH = 100 M☉; `m701`: `dr4std/grid/NGC5139_output/models/orblib_007_001/ml02.91`, M_BH = 12,287 M☉; identical q = 0.472, p = 0.961, u = 0.9997, ML = 2.915, fM_sBH = 1.96, fr_sBH = 0.72) passed the reproduction gate to **+0.0**:

| variant | χ²_kin(cf01) | χ²_kin(007_001) | Δχ²_IMBH | HST PM | Gaia PM | MUSE | LVM | RVS | reg(cf01/701) | conv |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `prod_col003` | **549,182.6** (gate `+0.0`) | **554,663.0** (gate `+0.0`) | **−5,480.4** | −3,003.5 | −2,261.6 | −92.8 | −9.7 | −112.7 | 16,422 / 22,677 | ok |
| `fix1b_col003` | 526,183.3 | 526,303.9 | **−120.6** | +2,291.1 | −2,201.0 | −93.6 | +2.4 | −119.4 | 4,152 / 4,253 | ok |
| `fix1b_flat1` | 525,315.1 | 525,470.8 | **−155.7** | +2,244.1 | −2,191.4 | −89.1 | +2.8 | −122.1 | 48 / 48 | ok |

Exact per-star −2 ln L (`nll_exact_shape`), 3D mass fidelity, and DF smoothness from the same scorecards:

| variant | ΔNLL_sh HST | ΔNLL_sh Gaia | ΔNLL_sh MUSE | nnz (cf01/701) | N_eff (cf01/701) | 40-sh core / out max | polar cap max (RMS) | HST SB RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prod_col003` | −413.5 | +3.4 | −5.2 | 18,353 / 15,032 | 1,484 / 1,434 | 0.01–0.07% / 2.45–2.58% | **0.54–1.05%** (0.25–0.32%) | 1.31–1.38% |
| `fix1b_col003` | +148.0 | +89.7 | −4.3 | 8,566 / 7,261 | 1,348 / 1,308 | 0.45–0.60% / 4.30–4.60% | **16.57–17.84%** (7.29–8.24%) | 1.91–2.01% |
| `fix1b_flat1` | +272.1 | −21.7 | −3.8 | 3,799 / 3,462 | 928 / 941 | 0.46–0.68% / 4.27–4.56% | **16.90–18.28%** (7.58–8.65%) | 1.91–2.00% |

HST radial ring split (Δχ²_unw / ΔNLL_sh, cf01 minus 007_001):
- `prod_col003`: `[0,15]` `+676 / +28`, `[15,30]` `+818 / +129`, `[30,50]` `+1,062 / +41`, `[50,100]` `+614 / +60`, `[100,200]` `−2,387 / −115`, `[200,320]` `−3,389 / −521`.
- `fix1b_col003`: `[0,15]` `+890 / +154`, `[15,30]` `+772 / +154`, `[30,50]` `+966 / +168`, `[50,100]` `+1,747 / +30`, `[100,200]` `+273 / +69`, `[200,320]` `−2,008 / −402`.
- `fix1b_flat1`: `[0,15]` `+887 / +149`, `[15,30]` `+770 / +154`, `[30,50]` `+976 / +176`, `[50,100]` `+1,732 / +34`, `[100,200]` `+265 / +82`, `[200,320]` `−2,045 / −298`.

**Key takeaway from Task 1:**
1. The missing cell `fix1b_col003` closes the main ambiguity of doc 11: switching from `prod` to `fix1b` mass rows while keeping the exact production ridge shifts Δχ²_IMBH by **+5,360** (`−5,480 → −121`), flipping HST from `−3,004` to `+2,291` (and exact HST NLL from `−414` to `+148`) and removing the `+6,255` ridge-penalty asymmetry (`16.4k/22.7k → 4.15k/4.25k`).
2. Once `fix1b` rows are used, changing the regulariser from `col003` to weak `flat1` changes Δχ²_IMBH by only **−35** (`−121 → −156`).
3. **Physical cost of `fix1b`:** loosening the 3D angular mass constraints causes the outer polar cap (`θ = 0–11°`) to depart from the MGE by **16.6–18.3%** (RMS 7.3–8.7%), vs **0.5–1.1%** (RMS 0.25–0.32%) under `prod`, and degrades projected SB RMS across all 5 datasets (HST 1.3→2.0%, MUSE 1.2→1.8%, LVM 2.3→3.4%, RVS 1.0→1.7%, Gaia 2.5→3.0%). Whether `prod` with KL (which removes the `col003` $G_{jj}$ tax without loosening the 3D mass constraints) avoids the bias while preserving 1% 3D fidelity is decided directly by `prod_rad{1,10,100}` / `prod_flat10` in Task 2 below.

---

## 2. Task 2 — Certified primal-dual active-set solver and 12-variant audit

Scripts:
- `experiments/fitstat/node_workspace/audit_reg/audit_reg_fast.py`
- `experiments/fitstat/node_workspace/audit_reg/run_audit_reg_fast.sh`

### 2a. Scaling and synthetic validation (vs Lawson–Hanson reference)
In `audit_reg`, the diagonal regulariser `add` is added to the raw Gram `G` before column normalisation `cn_j = sqrt(G_jj)` (`P_ij = G_ij / (cn_i cn_j)`), with `q = -v / (cn * b_max)`, `a = b_max / cn`, `m = 1.0`. The per-column ridge already inside `P` is therefore `ridge_shift_j = add_j / cn_j^2`, and `chi2_scale = b_max^2`.

`audit_reg_fast.py --selftest` tests 7 ill-conditioned synthetic QPs (column norms spanning 5 decades, `col003`, `flat1`, `rad1/10/100`, zero-column edge case, wide `n=200`) against Lawson–Hanson (`scipy.optimize.nnls`) + exact KKT active-set refinement:

| case | ADMM iters | polished | KKT gap | max\|Δw\| | Δobj | supp_symdiff | \|S\| |
|---|---:|---|---:|---:|---:|---:|---:|
| `col003_illcond` | 30 | True | 1.57e-22 | 7.75e-14 | −3.73e-09 | 0 | 21 |
| `flat1_weak` | 30 | True | 5.68e-17 | 1.83e-13 | −1.49e-08 | 0 | 24 |
| `rad1_nonunif` | 30 | True | 1.16e-19 | 3.35e-14 | +2.33e-10 | 0 | 28 |
| `rad10_nonunif` | 40 | True | 1.16e-21 | 3.58e-13 | +9.31e-10 | 0 | 38 |
| `rad100_nonunif` | 30 | True | 1.07e-22 | 1.22e-12 | +1.86e-09 | 0 | 45 |
| `col003_zerocol` | 50 | True | 3.66e-11 | 8.27e-15 | +5.46e-12 | 0 | 17 |
| `rad10_wide_n200` | 30 | True | 7.84e-19 | 7.37e-13 | −1.86e-08 | 0 | 64 |

### 2b. Real-cache validation against plain ADMM (`audreg_701` killed after 3/3 match)
| model | variant | plain ADMM (it / time) | certified (it / time) | speedup | max\|Δw\| | supp_symdiff | Δkinchi2 | Δobj_reg | KKT gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m701` | `prod_col003` | 659 / 1,390 s | 110 / 187 s | 7.4× | 9.08e-10 | **0** (15,032) | +0.001 | +2.5e-6 | 1.48e-17 |
| `m701` | `fix1b_col003` | 7,641 / 10,888 s (3.0 h) | 490 / 250 s | **43×** | 5.99e-09 | **0** (7,261) | +0.001 | −6.0e-6 | 5.71e-18 |
| `m701` | `fix1b_flat1` | 18,700 / 23,993 s (6.7 h) | 400 / 207 s | **116×** | 2.68e-09 | **0** (3,462) | −0.000 | −9.7e-8 | 5.80e-14 |
| `cf01` | `prod_col003` | 560 / 1,286 s | 80 / 209 s | 6.2× | 3.86e-09 | **0** (18,353) | +0.001 | +2.3e-6 | 2.72e-17 |
| `cf01` | `fix1b_col003` | 950 / 1,918 s | 150 / 175 s | 11× | 3.72e-09 | **0** (8,566) | +0.001 | +1.1e-7 | 6.84e-18 |
| `cf01` | `fix1b_flat1` | 19,226 / 29,252 s (8.1 h) | *running (`audreg_cert_cf01_v2_n12`)* | — | — | — | — | — | — |

**Note for `pjs902/dynamite` (`feature/production` / `feature/production-v3-kl`):**
In the initial `cf01` run, `fix1b_flat1` stalled for 45 min with no polish completion. The trigger in `0de7c1c:weight_solvers.py:878-880` (`_AdmmPolish.step`) requires `np.array_equal(supp, last)` across `every=10` iterations AND permanently stops after `max_attempts=8`. On a weakly regularised low-M_BH library, a single near-zero boundary orbit flickering in/out of `z > 0` blocks exact support-freeze indefinitely (or early attempts exhaust `max_attempts`). Hardening `_AdmmPolish.step` with an unconditional periodic retry (e.g. every 250 iterations, `max_attempts=60`, `max_rounds=60`) prevents this stall and should be ported to `feature/production` before Grid v3.

### 2c. Full 12-variant regulariser × mass-row table
*(In progress: `audreg_cert_m701_n13` has certified 8/12 variants; `audreg_cert_cf01_v2_n12` resumed on `fix1b_flat1`. Will be completed as soon as both finish.)*

---

## 3. Task 3 — Gaia PM (and HST PM) diagonal-vs-exact anomaly

Script: `experiments/fitstat/node_workspace/dr4std/inference/gaia_hst_decomp.py`
Node job: `gaia_hst_decomp_v2_n13` (exit 0, 2026-12-17 14:21 UTC); output `$W/dr4std/inference/gaia_hst_decomp.json`.
Models: the 6 production κ models (`012_002`, `007_001`, `013_010`, `016_010`, `005_004`, `004_004`) evaluated with saved `orbit_weights.ecsv` and `dr4std/grid/config_turbo_v3.yaml`.

### 3a. Exact definitions in `ab_scorecard.py`
1. **`chi2_unw`** (`ab_scorecard.py:293–298`): For each aperture $a$ and velocity cell $c$, DYNAMITE scales the normalised `veldist` histogram $h^{\rm obs}_{a,c}$ (`PM_2dhist / sum(PM_2dhist)`) and its uncertainty $\sigma_{a,c}$ (`PM_2dhist_sigma / sum(PM_2dhist)`) by the observed MGE projected mass $M^{\rm obs}_a$ (`ws.projected_masses`), and sums
   $$\chi^2_{\rm unw} = \sum_{a,c} \left(\frac{h^{\rm mod}_{a,c} - M^{\rm obs}_a h^{\rm obs}_{a,c}}{M^{\rm obs}_a \sigma_{a,c}}\right)^2,$$
   where $h^{\rm mod}_{a,c} = \sum_k w_k H_{k,a,c}$ sums over cells to $M^{\rm mod}_a$ (not $M^{\rm obs}_a$). All non-zero-error cells enter (there are zero `err == 0` cells in both Gaia and HST).
2. **`nll_exact_shape`** (`ab_scorecard.py:55–73, 323–330`): Normalises the model histogram per aperture to unit sum, $\tilde{h}^{\rm mod}_{a,c} = \max(h^{\rm mod}_{a,c}, 0) / \sum_{c'} \max(h^{\rm mod}_{a,c'}, 0)$, convolves each star $s \in a$ with its CSR error kernel $(c, m_{s,c})$ (`PM_star_cell`, `PM_star_mass`), and sums
   $$-2\ln L_{\rm exact,shape} = -2 \sum_{a} \sum_{s \in a} \ln \max\!\left(\sum_c m_{s,c}\,\tilde{h}^{\rm mod}_{a,c},\; 10^{-30}\right).$$
   `nll_exact_ext` adds the extended-Poisson projected-mass term $-2 N_a \ln r_a + 2 N_a (r_a - 1)$ with $r_a = M^{\rm mod}_a / M^{\rm obs}_a$.
3. **CSR / indexing sanity check:** Correlating the empirical per-cell star mass reconstructed from `PM_star_cell`/`PM_star_mass` against `PM_2dhist` gives `r = 0.97591` (C-order) vs `0.87397` (transposed) for Gaia (`0.97835` vs `PM_lap_h0`), and `0.94088` vs `0.83104` for HST (`0.94377` vs `PM_lap_h0`). **There is no indexing, transpose, or normalisation bug in `ab_scorecard.py`.**

### 3b. Gaia PM decomposition: radial profile, cell classes, and error-model test

Summary across the 6 production models (69 apertures, 27×27 grid, `vxrange = vyrange = 55.7 km/s`, `R = 343.9″–1,994.6″`, 30,035 stars):

| model | `chi2_unw` | `chi2_diag_norm` | `chi2_pois` ($\sqrt{\max(h,1/N)/N}$) | `chi2_pearson` ($\sqrt{h_{\rm mod}/N}$) | `nll_exact_shape` | `nll_exact_ext` |
|---|---:|---:|---:|---:|---:|---:|
| `orblib_012_002` | 53,215.9 | 53,546.9 | 4,009.2 | 3,818.2 | 264,872.0 | 264,881.2 |
| `orblib_007_001` | 59,246.6 | 59,433.8 | 4,382.9 | 4,117.4 | 265,136.4 | 265,146.3 |
| `orblib_013_010` | 51,570.6 | 51,527.6 | 4,266.5 | 4,332.9 | 265,238.6 | 265,247.9 |
| `orblib_016_010` | 49,331.4 | 49,355.1 | 4,180.2 | 4,339.2 | 265,281.4 | 265,289.7 |
| `orblib_005_004` | 55,470.9 | 55,313.7 | 4,639.7 | 4,646.5 | 265,401.4 | 265,411.8 |
| `orblib_004_004` | 61,929.0 | 62,338.5 | 4,600.6 | 4,330.1 | 265,210.7 | 265,220.8 |
| **15-pair slope vs `nll_sh`** | **−0.637** (`r = −0.31`) | **−1.513** (`r = −0.34`) | **+0.960** (`r = +0.44`) | **+1.515** (`r = +0.966`) | 1.000 | 1.000 |

**Radial profile (explicit check for outer/tidal region `r_t ≈ 2,500–2,880″`):**
This pack's Gaia PM terminates at `R = 1,994.6″` (zero bins beyond `2,000″`). Breaking down the two headline contrasts (`004_004 − 016_010`: `+12,597.5` diag vs `−70.7` exact; `007_001 − 016_010`: `+9,915.1` diag vs `−145.0` exact) by radius:

| R band (arcsec) | n_ap | `ncorr_godambe` med κ_5d | `004−016` Δχ²_unw | `004−016` ΔNLL_sh | `004−016` Δχ²_pearson | `007−016` Δχ²_unw | `007−016` ΔNLL_sh | ratio (004−016) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[0, 350)` | 2 | 57.7 | +712.9 | +14.1 | +9.2 | +658.0 | +12.1 | **50.6×** |
| `[350, 700)` | 13 | 25.4 | **+12,772.4** | **+414.5** | +434.0 | **+9,475.9** | **+339.5** | **30.8×** |
| `[700, 1000)` | 18 | 14.8 | +623.9 | −187.1 | −165.0 | +644.0 | −206.7 | sign flip |
| `[1000, 1500)` | 23 | 13.6 | −1,239.3 | −271.4 | −252.8 | −829.0 | −256.1 | **4.6×** |
| `[1500, 2000)` | 13 | 14.9 | −272.4 | −40.8 | −34.5 | −33.8 | −33.8 | **6.7×** |
| **Total** | **69** | — | **+12,597.5** | **−70.7** | **−9.1** | **+9,915.1** | **−145.0** | **sign flip** |

**Cell-class decomposition (`004_004 − 016_010` / `007_001 − 016_010`):**
- Floored cells (`e ≤ 1.01 e_min`): `−30.6` (`−0.2%`) / `+288.8` (`+2.9%`) — **NOT the driver**.
- Zero-star cells (CSR star mass = 0): `+3.1` / `−0.0` — **NOT the driver**.
- Border ring cells: `0.0` / `0.0` — **NOT the driver**.
- SB-mismatch leak (`chi2_unw − chi2_diag_norm`): `−386.0` / `−163.6` — **NOT the driver**.
- **Peak (`h ≥ 5e-3`):** `+405.2` / `+50.7` (med $N\sigma^2/h = 0.270$).
- **Mid-core (`1e-3 ≤ h < 5e-3`):** **`+6,669.9` (53%)** / **`+5,222.4` (53%)** (med $N\sigma^2/h = 0.099$: **10× below Poisson variance**).
- **Wing (`1e-4 ≤ h < 1e-3`):** **`+5,282.4` (42%)** / **`+4,233.8` (43%)** (med $N\sigma^2/h = 0.036$: **28× below Poisson variance**).
- **Tail (`h < 1e-4`):** `+240.0` / `+408.3`.

**Concrete single-aperture / single-cell illustration:**
Aperture 32 (`R = 480.7″`, `N = 524` stars) alone accounts for **+2,961.6** of the +12,598 Gaia difference (`chi2`: `4,826.4` vs `1,864.8`), while its exact per-star difference is only **`+44.88`** (`chi2_pearson = +41.6`) — a **66× exaggeration**. Its single worst cell `(vx, vy) = (0.0, −33.0) km/s` contains **`0.63` stars** (`h_obs = 4.50e-4`, `modA = 2.72e-3`, `modB = 1.53e-3`), yet `veldist` assigns `err = 1.42e-4` (`N σ²/h = 0.0234`, **43× smaller variance than Poisson $h_{\rm obs}/N$**, and **256× smaller than $h_{\rm mod}/N$**), generating **`d_chi2 = +186.2` from one 0.6-star cell**.

**Physical mechanism of the sign flip:**
1. `veldist` (`src/veldist/veldist2d.py:999–1010`) exports `PM_2dhist_sigma = (p84 − p16)/2`, the *marginal* posterior width of a spatially smoothed 2D density. Smoothing correlates adjacent cells and shrinks marginal variances **10–43× below independent multinomial $h/N$** in the core and wings.
2. Because Gaia uses one fixed velocity grid (`±55.7 km/s`) across radii where $\sigma_v$ drops by 2× from `350–700″` (`σ_R = 11.7 km/s`) to `1,500–2,000″` (`5.8 km/s`), the inner apertures cover 4× more active velocity cells and have 2–4× higher correlation (`ncorr_godambe` = 25–58 at `<700″` vs 13.6–14.9 at `>1,000″`). Moreover, all 6 models are ~10% hotter than Gaia at `350–700″` (`mod σ_R = 12.9` vs `11.7 km/s`), so `h_mod` exceeds `h_obs` by 3–6× in the wings, compounding the denominator underestimate.
3. Exact `-2 ln L` has opposite preferences inside vs outside `700″` (`+429` at `<700″` vs `−499` at `700–2,000″`, net `−71`). Diagonal χ² amplifies the inner `+429` by **31.4×** (`+13,485`) and the outer `−312` (`1,000–2,000″`) by only **4.8×** (`−1,512`), completely inverting the sign of total Gaia Δχ².

### 3c. HST PM check (89% of χ²)
HST (`1,406` apertures, 23×23 grid, `R = 3.5″–372.5″`, 610,822 stars) shows the **same** GP variance shrinkage: median $N\sigma^2/h$ = `0.096` (peak), `0.050` (mid-core), `0.020` (wings: **50× below Poisson**), and `ncorr_godambe` declines more mildly with radius (`44` at `<30″` → `27` at `200–400″`).
- Across all 15 pairs, `chi2_unw` retains a positive slope against `nll_exact_shape`: **`slope = +4.826, r = +0.401`** (`chi2_diag_norm`: `+4.738, r = +0.312`; SB leak is `1.2–1.8k`).
- However, on `004_004 − 016_010` even HST flips sign (`d_chi2_unw = −2,916` vs `d_nll_sh = +716`): inner peak+core favours `016_010` (`+11,232`), while outer wings (`1e-4..1e-3`, `R = 100–400″`) pull `−13,982` in the opposite direction.
- Note that raw-histogram `chi2_pois` / `chi2_pearson` without measurement-error convolution do not match `nll_exact_shape` in HST (`r = −0.40 / −0.31`) because HST's `PM_2dhist` is error-deconvolved (and marginal-median shifted) relative to raw star counts, whereas Gaia's PM errors are tiny relative to its dispersion.

### 3d. 1D `veldist` check (MUSE and RVS) and principled proposed fix
Checking 1D LOSVD histograms in the same input pack (`veldist_kinematics.ecsv` for MUSE, `rvs_veldist_kinematics.ecsv` for RVS) shows the exact $\ell^d$ scaling of GP correlation shrinkage:
- **MUSE** (`166` aps, `21` bins, `R = 15″–339″`, med $N = 146$): **100%** of non-floored bins have $\sigma < \sqrt{h/N}$; median $N\sigma^2/h = 0.216$ (uniform across peak `0.218`, core `0.290`, wing `0.216` — ~4.6× below independent multinomial variance, matching empirical $\kappa_{\rm MUSE} \approx 6.4$).
- **RVS** (`18` aps, `26` bins, `R = 561″–2,460″`, med $N = 94$): **99%** of non-floored bins have $\sigma < \sqrt{h/N}$; median $N\sigma^2/h = 0.213$ (peak `0.206`, core `0.283`, wing `0.198` — ~4.7× below multinomial).

Because 1D smoothing shrinks variance uniformly by ~4.6× ($\sim \ell^1$) while 2D smoothing shrinks variance by 10–50× ($\sim \ell^2$, strongly wing- and radius-dependent in Gaia), the principled fix applies uniformly to **all `veldist` histograms (1D and 2D)** while staying strictly within **veldist histograms + DYNAMITE diagonal χ²** (rule A2, no ad-hoc dataset weights A5):
- **Primary recommendation (parameter-free multinomial variance floor in `veldist` export):** In `clip_uncertainties()` / DYNAMITE export (both 1D and 2D), enforce
  $$\sigma_{a,c}^{\rm eff} = \max\!\left(\sigma_{a,c}^{\rm veldist},\; \sqrt{\frac{\max(h_{a,c},\, 1/N_a)}{N_a}}\right).$$
  **Why principled:** A histogram of $N_a$ stars cannot carry smaller independent per-cell variance than a multinomial sample of $N_a$ stars; `sigma_veldist < sqrt(h/N)` arises purely because the GP smoothness prior borrows strength across neighboring cells, which double-counts stars when off-diagonal covariances are dropped in DYNAMITE's diagonal χ². Flooring at the independent multinomial variance simultaneously eliminates the 30–50× 2D wing-vs-peak distortion, the 6× inner-vs-outer Gaia radial amplification, and the 1D-vs-2D scale mismatch, placing MUSE, RVS, HST, and Gaia on the same ~1× likelihood scale with **zero free parameters**. *(Note: per-aperture scalar inflation $\sqrt{\kappa_a}$ fixes only the 2× radial gradient, not the 30–50× wing-vs-peak distortion.)*
- **Before adopting in Grid v3:** test this floor in an A/B check against `nll_exact_shape` on both HST and Gaia (confirming whether deconvolved HST also improves correlation from `r = 0.40` upward once $N\sigma^2/h \ge 1$).

---

## 4. Task 4 — σ_mc under KL λ = 10 (`rerun_top` + grid top-5)

Script: `experiments/fitstat/node_workspace/dr4std/rerun_top/resolve_kl.py` + `run_resolve_kl.sh`.
Code: `$W/tmp/dyn_v3/v3kl` (`feature/production-v3-kl`, `0de7c1c`), `ridge_mode: pearson_kl_mrad`, `ridge_kl_lambda: 10`, `admm_rho: 0.3`, `admm_polish_gap: 1e-6`, production mass rows.
Jobs `rerun_kl10_p1_n12` and `rerun_kl10_p2_n13` running (16 libraries total; 2 done so far). Full table and pooled σ_mc vs production ridge will be populated on completion.

---

## 5. Task 5 — Basin `ps_replicas` retry

Script: `experiments/fitstat/node_workspace/dr4std/inference/posterior_scale_jobs/replicas_basin_retry4.sh` (fixes `--perturb -1e-6` → `--perturb=-1e-6`; `replicas_basin.sh` also mirrored).
Job: `ps_rep_retry4_n12`.

Completed so far (all 5 `orblib_012_002` best-model replicas complete; Wave 2 `m005_s4244`, `m016_s4244` running):
- `b012_s4242` (seed 4242, perturb 0): `kinchi2 = 553,257.75` (`d_kin = +0.0`)
- `b012_s4243` (seed 4243, +1e-6): `kinchi2 = 553,706.53` (`d_kin = +448.8`)
- `b012_s4244` (seed 4244, −1e-6): `kinchi2 = 553,288.39` (`d_kin = +30.6`)
- `b012_s4245` (seed 4245, +1e-6): `kinchi2 = 553,179.08` (`d_kin = −78.7`)
- `b012_s4246` (seed 4246, −1e-6): `kinchi2 = 553,379.96` (`d_kin = +122.2`)
- **SD over the 5 `012_002` M/L-perturbed replicas = `201.3` (4 dof).**
- Distant models so far: `m005_s4243` (`d_kin = +63.1`), `m016_s4243` (`d_kin = +138.9`); `m005_s4244` and `m016_s4244` running.

---

## What has not been checked yet
- Full 12-variant Task 2 matrix (`audreg_cert_m701_n13` at 8/12, `audreg_cert_cf01_v2_n12` resumed on `fix1b_flat1`).
- Full 16-library Task 4 KL σ_mc and top-5 ranking (`rerun_kl10_p1_n12`, `rerun_kl10_p2_n13` running).
- Wave 2 of Task 5 (`m005_s4244`, `m016_s4244`).
- Direct A/B test of the proposed multinomial variance floor $\sigma = \max(\sigma_{\rm veldist}, \sqrt{\max(h,1/N)/N})$ inside a DYNAMITE weight solve (only evaluated post-hoc on saved weights for Task 3).
