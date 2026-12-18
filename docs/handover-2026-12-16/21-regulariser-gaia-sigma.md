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
| **Certified active-set solver (Task 2)** | **VALIDATED (8/8 synthetic + 6/6 real on `m701` and `cf01`); 43–1,031× faster than plain ADMM** | Synthetic vs Lawson–Hanson: `supp_symdiff = 0`, `max\|Δw\| ≤ 2.8e-12`, `gap = 0.00e+00`. Real validation vs plain ADMM: `m701` (`prod_col003`, `fix1b_col003`, `fix1b_flat1`) `supp_symdiff = 0`, `max\|Δw\| ≤ 6.0e-9`, `\|Δkinchi2\| ≤ 0.001`, `fix1b_flat1` `207 s vs 6.7 h` (`116×`); `cf01` (`prod_col003`, `fix1b_col003`, `fix1b_flat1`) `max\|Δw\| ≤ 5.1e-9`, `\|Δkinchi2\| ≤ 0.001`, `fix1b_flat1` **`28.4 s vs 8.1 h` (`1,031×`)** via `libqp_gram.so` WSEQP fast-path (`gap = 1.24e-7`, `d_obj = −4.4e-6`). Legacy plain-ADMM jobs `audreg_701` and `audreg_cf01` both cleared & killed. |
| **Mass rows (`prod` vs `fix1b`), λ rule & KL IMBH bias (Task 2)** | **ADOPT `fix1b` (`shell_plus_outer_polar`) + `pearson_kl_mrad` (`λ = 10`); KL does NOT bias `Δχ²_IMBH`** | Complete 2×2 factorial (`cf01 − m701`, all `gap ≤ 1.2e-7`): `prod_col003` `−5,480.4` (HST `−3,004`, reg `16.4k/22.7k`) → `prod_rad10` `−4,299.7` (HST `−1,817`, exact HST `−394`, reg `167/167`) → `fix1b_col003` `−120.6` (HST `+2,291`, reg `4.15k/4.25k`) → **`fix1b_rad10` `−153.4` (HST `+2,247`, exact HST `+167`, reg `180/178`)**. Legacy `prod` retains `−4,300` IMBH bias even under KL, keeps `σ_mc ≈ 89`, and stalls `MF-WSEQP` via 2,046 collinear dust orbits. On `fix1b`, `rad{1, 10, 100}` give `Δ = −156.9, −153.4, −127.9` (10× plateau shift **`+3.5` χ²**, penalty `178–180 ≤ σ_Δ`, 2.5× smaller than `flat10` `447–452`). Residual `−153.4` is from Gaia `−2,192` being `103×` inflated over its `−20.9` exact NLL. *(Trade-off: `fix1b` lets the 3D outer polar cap `θ = 0–11°` deviate `16.6–18.3%` from MGE vs `0.5–1.1%` under `prod`.)* |
| **Gaia PM +12.6k diag-vs-exact anomaly (Task 3)** | **REAL PROPERTY OF `veldist` MARGINAL ERROR MODEL (not a bug, not outer/tidal bins, not floor cells)** | 101% of `+12,598` (`004_004−016_010`) and 96% of `+9,915` (`007_001−016_010`) come from the **innermost 13 Gaia apertures `R = 350–700″`** (pack ends at `1,994.6″ < r_t`). 95% sits in non-floored mid-core (`+6,670`) + wing (`+5,282`) cells where `veldist` GP smoothing shrinks cell variance **10–43× below independent multinomial $h/N$**. Inner Gaia is 2× hotter (`ncorr_godambe` 25–58 vs 14 at >1000″), amplifying inner Gaia (`+429` exact) by **31.4× → `+13,485`** while outer Gaia (`−312` exact) is amplified only **4.8× → `−1,512`**, flipping total Gaia Δχ² (`r = −0.31`). Replacing cell errors with Pearson $\sqrt{h_{\rm mod}/N}$ gives **`r = +0.966`** across all 15 pairs; multinomial floor $\sqrt{\max(h_{\rm obs},1/N)/N}$ restores positive slope (`+0.96`, `r = +0.44`). **Proposed principled fix (for user decision):** floor exported `PM_2dhist_sigma` at $\sqrt{\max(h, 1/N)/N}$ in `veldist` (stays strictly inside veldist histograms + DYNAMITE χ²). |
| **HST PM check (Task 3)** | **Same wing variance shrinkage (`Nσ²/h = 0.020`), milder net effect (`slope = +4.83, r = +0.40`)** | Overall positive correlation with exact `-2 ln L`, though `004_004 − 016_010` flips sign (`−2,916` diag vs `+716` exact) due to outer-HST wing cells (`−13,982`). |
| **Multinomial variance floor A/B across all 4 `veldist` datasets (Task 6, user directive)** | **DECISIVE SPLIT: FIXES Gaia/MUSE/RVS 1:1, but BREAKS HST PM because `veldist2d` `prior="gaussian_core"` Gaussianizes HST `PM_2dhist`** | Scoring-only (6 models): Gaia flips `κ = −0.64 → +1.02` (`r = −0.31 → +0.46`; `floor_quad`: `κ = +0.82, r = +0.63`), MUSE `κ = +6.41 → +1.54` (`r = +0.985`), RVS span `377 → 40.2` (9.4×); **HST breaks (`κ = −0.08, r = −0.37`)**. Certified `fix1b` re-solve A/B (`cf01 − 007_001`, 4/4 `gap ≤ 7.2e-17`): Gaia is calibrated **1:1** (`−54.8` vs `−59.4` exact, and Gaia exact `-2lnL` improves by **`−1,211` / `−1,173`** on both models!), whereas HST flips against IMBH (`−762.9` diag vs **`+1,132.5` exact**, a `1,896`-pt sign inversion) and worsens HST exact `-2lnL` by `+2,349` / `+1,289`. **Root cause:** `veldist2d.py:61` (`SIGMA3_RATE_2D = 0.35`, uncalibrated from 1D) collapses sparse `23×23` HST bins (`N ≈ 430`) onto a bivariate Gaussian (`K = 1.984–1.991`, `67.6×` fake wing excess at `60–75 km/s`, `9,950` worse exact `-2lnL`), whereas real unsharpened positive HST stars (`h_emp_unsh`) AND all 6 Schwarzschild models match (`K = 1.77–1.78`, `r = +0.880`). **Verdict:** Do **NOT** floor `gaussian_core` HST `PM_2dhist`; re-test `mfloor` once `veldist2d` replaces `gaussian_core` with a kurtosis-preserving core (`gg_core`), OR adopt `statistic: laplace`. |
| **σ_mc under KL λ=10 (Task 4)** | **16/16 `fix1b` CERTIFIED (`gap ≤ 9.0e-18`): pooled `σ_mc` collapses `8.21×` (`228.42 → 27.82`, 11 dof), top-5 ranking 100% preserved** | Under `fix1b` (`shell_plus_outer_polar`) + `pearson_kl_mrad` `λ = 10` (`mf_wseqp` in `62–94 s`/solve): `012_002` SD drops `375.0 → 36.0` (`10.4×`), `007_001` `244.2 → 17.8` (`13.7×`), `013_010` `108.2 → 30.0`, `011_003` `67.7 → 23.8`, `007_003` `10.1 → 23.0`. Ranking `012_002 < 007_001 < 013_010 < 011_003 < 007_003` is unchanged, while `#1 vs #2` separation jumps from `738.5` (`3.2 σ_mc`) to **`2,503.4` (`90.0 σ_mc`)**. On legacy `prod` mass rows (12/16 certified, 7 dof), KL alone reduces `σ_mc` modestly (`111.41 → 89.35`), proving `fix1b` mass rows + KL together drive the `8.21×` noise collapse. |
| **Basin `ps_replicas` retry (Task 5)** | **COMPLETE (9/9 replicas done; exit 0)** | `012_002` (5 replicas): d_kin = `+0.0, +448.8, +30.6, −78.7, +122.2` → **SD = `201.3`** (4 dof); `005_004` (2): `+63.1, +139.1` → **SD = `53.7`** (1 dof); `016_010` (2): `+138.9, +4.2` → **SD = `95.2`** (1 dof). **Pooled basin M/L-perturbed σ_mc = `170.3` (6 dof)**, confirming σ_mc ≈ 170–210 (not ~2.5–3k). |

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
| `cf01` | `fix1b_flat1` | 19,226 / 29,252 s (8.1 h) | **21 (WSEQP) / 28.4 s** | **1,031×** | 5.07e-09 | **6** (3,793 vs 3,799) | −0.000 | −4.4e-6 | 1.24e-07 |

*(On `cf01` `fix1b_flat1`, WSEQP finds a slightly lower objective `d_obj = −4.4e-6` than plain ADMM, cleanly zeroing 6 `~1e-9` residual weights; both legacy plain-ADMM jobs `audreg_701` and `audreg_cf01` were cleared and killed.)*

**Solver notes for `pjs902/dynamite` (`feature/production`):**
1. Exact 10-iter support-freeze (`array_equal(supp, last)`) + `max_attempts=8` in `0de7c1c:_AdmmPolish` stalled weak-KL solves when a single boundary orbit flickered; adding unconditional periodic retries (`periodic=250`, `max_attempts=60`) and Cauchy-interlacing backtracking on rank-deficient bulk additions (ported to `dynamite-prod` by Track 2) fixed `m701`.
2. Simultaneous primal-drop + bulk-add (`union1d(S[xS>0], neg_idx[:k])`) still oscillated on `cf01` `fix1b_flat1`; wiring `$W/dynamite-prod-v2/dynamite/libqp_gram.so` (`WSEQP`, read-only on `P`, no 45k Cholesky) as a fast-path in `audit_reg_fast.py` certified all 6 `fix1b` KL variants on `cf01` in **`27–35 s` each** (`gap = 0.00e+00 .. 1.24e-07`, `8/8` synthetic `--selftest` cases `gap = 0.00e+00`, `supp_diff = 0`).

### 2c. Full certified regulariser × mass-row table (`cf01` vs `m701`)

Scorecards mirrored locally to `experiments/fitstat/node_workspace/audit_reg/{cf01,m701}_cert_scorecard.json` (plus `prod_rad10` on `cf01` from certified `resolves/cf01_raw_kl10`, `gap = 0`, `ADMM 250 iters`):

| variant | `cf01` χ²_kin | `m701` χ²_kin | **Δχ²_IMBH** | ΔHST | ΔGaia | ΔMUSE | ΔLVM | ΔRVS | ΔNLL_H | ΔNLL_G | reg (`cf01/701`) | polar cap max | max KKT gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `prod_col003` | 549,182.6 | 554,663.0 | **−5,480.4** | −3,003.5 | −2,261.6 | −92.8 | −9.7 | −112.7 | −413.5 | +3.4 | 16,422 / 22,677 | 0.5 / 1.1% | 2.7e-17 |
| `prod_rad1` | *(running)* | 550,275.4 | — | — | — | — | — | — | — | — | — / 17 | — / 0.9% | 0.0e+00 |
| **`prod_rad10`**\* | 545,980.3 | 550,280.1 | **−4,299.7** | **−1,817.1** | −2,276.8 | −86.3 | −9.6 | −109.9 | **−394.3** | −1.0 | ~167 / 167 | ~0.9 / 0.9% | 0.0e+00 |
| `prod_rad100` | *(running)* | 550,408.2 | — | — | — | — | — | — | — | — | — / 1,467 | — / 0.9% | 0.0e+00 |
| `fix1b_col003` | 526,183.3 | 526,303.9 | **−120.6** | +2,291.1 | −2,201.0 | −93.6 | +2.4 | −119.4 | +148.0 | +89.7 | 4,152 / 4,253 | 17.8 / 16.6% | 6.8e-18 |
| `fix1b_flat1` | 525,315.1 | 525,470.8 | **−155.7** | +2,244.1 | −2,191.4 | −89.1 | +2.8 | −122.1 | +272.1 | −21.7 | 48 / 48 | 18.3 / 16.9% | 1.2e-07 |
| `fix1b_flat10` | 525,340.0 | 525,483.3 | **−143.3** | +2,260.7 | −2,195.4 | −89.8 | +3.1 | −121.9 | +67.0 | −21.9 | 447 / 452 | 18.2 / 16.9% | 5.3e-15 |
| `fix1b_flat100` | 525,778.5 | 525,919.3 | **−140.8** | +2,277.7 | −2,203.9 | −93.9 | +2.9 | −123.5 | +260.4 | −21.0 | 3,369 / 3,471 | 18.0 / 17.0% | 5.9e-16 |
| `fix1b_rad1` | 525,314.6 | 525,471.5 | **−156.9** | +2,242.7 | −2,191.1 | −89.1 | +2.7 | −122.1 | +271.8 | −21.5 | 19 / 18 | 18.3 / 16.9% | 1.6e-14 |
| **`fix1b_rad10`** | 525,326.7 | 525,480.1 | **−153.4** | **+2,247.2** | −2,191.7 | −89.6 | +2.8 | −122.1 | **+167.0** | **−20.9** | **180 / 178** | 18.3 / 16.9% | 1.6e-15 |
| `fix1b_rad100` | 525,520.2 | 525,648.1 | **−127.9** | +2,292.8 | −2,212.3 | −91.6 | +3.4 | −120.2 | +150.6 | −19.6 | 1,459 / 1,496 | 18.1 / 16.9% | 1.5e-16 |

*\*`cf01` `prod_rad10` is from certified `dr4std/multinomial_ab/resolves/cf01_raw_kl10` (`gap = 0`, `nnz = 7,902`, `N_eff = 937.4`), matching `m701` `prod_rad10` (`nnz = 7,309`, `N_eff = 939.9`). Note that DYNAMITE's `intrinsic_mass_mode = shell_plus_outer_polar` (used in Task 4 and Task 6c, where `cf01` `raw_kl10 = 524,897.6` vs `007_001 = 524,968.5`, `Δ = −70.9`, `HST = +2,337.1`) is ~430–510 χ² lower than `audit_reg`'s `fix1b` (`525,326.7` vs `525,480.1`) due to slightly fewer outer angular constraint rows in the production DYNAMITE implementation.*

**Decisive Task 2 verdicts:**
1. **Mass rows (`prod` vs `fix1b`) — ADOPT `fix1b` (`shell_plus_outer_polar`):** Replacing `col003` with KL `λ = 10` on legacy `prod` removes only `+1,180.7` of the `−5,480.4` IMBH bias, **leaving `−4,299.7` of mass-row bias** (`HST = −1,817.1`, exact HST `-2lnL = −394.3`), `σ_mc ≈ 89`, and 2,046 collinear dust orbits that stall `MF-WSEQP`. Switching to `fix1b` eliminates the remaining `+4,146` bias (flipping HST to **`+2,247.2`** and exact HST `-2lnL` to **`+167.0`**), collapses `σ_mc` `8.21×` (`228.4 → 27.8`), and allows `MF-WSEQP` to certify 16/16 solves to `1e-18` in `62–94 s`.
2. **λ rule (doc 11 §3) — ADOPT `pearson_kl_mrad`, `λ = 10`:** Across `fix1b_rad{1, 10, 100}`, `Δχ²_IMBH` sits on a flat plateau (`−156.9, −153.4, −127.9`; 10× shift `rad1 → rad10` is only **`+3.5` χ²**; per-model `χ²_kin` shifts by `+12.1` on `cf01` and `+8.7` on `m701`). At `λ = 10`, the regularisation penalty (`179.8 / 178.3`) is symmetric to `1.5` χ², stays below `σ_Δ ≈ 250–300`, and is `2.5×` smaller than `flat10` (`447 / 452`).
3. **Does KL bias `Δχ²_IMBH`?** **No.** On `fix1b`, `rad10` shifts `Δχ²_IMBH` by only `+3.5` relative to `rad1` (`λ = 1`), and on `prod`, `rad10` removes `+1,181` of the `col003` Gram-diagonal ridge tax (`16.4k/22.7k → 167/167`). The residual `−153.4` (`−70.9` in `shell_plus_outer_polar`) is caused by raw Gaia `Δ = −2,192` being `103×` inflated over Gaia's true exact `-2lnL` (`−20.9`), which cancels HST's `+2,247` (`+167` exact) preference for the IMBH.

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

Scripts:
- `experiments/fitstat/node_workspace/dr4std/rerun_top/resolve_kl.py`
- `experiments/fitstat/node_workspace/dr4std/rerun_top/run_resolve_kl.sh`
- Local summary JSON: `experiments/fitstat/node_workspace/dr4std/rerun_top/kl10_fix1b_summary.json`

### 4a. Grid v3 `fix1b` (`shell_plus_outer_polar`) + `pearson_kl_mrad` λ = 10 — **16/16 CERTIFIED (`gap = 1.15e-18 .. 8.99e-18`)**

Re-solved all 16 `rerun_top` + grid top-5 orbit libraries (no re-integration) using `$W/dynamite-prod-v2` (`9da0f3d`, `nnls_solver: mf_wseqp`, `mf_wseqp_precision: mixed`, `mf_wseqp_tol: 1e-10`, `intrinsic_mass_mode: shell_plus_outer_polar`, `ridge_mode: pearson_kl_mrad`, `ridge_kl_lambda: 10`). Every single solve certified to machine precision (`1.15e-18 .. 8.99e-18`) in **`61.8–93.7 s`** (`15–19` active-set rounds, `nnz = 3,241–3,618`):

| model | seeds | prod (`prod + col003`) mean ± SD | `fix1b + KL λ=10` mean ± SD | SD reduction | `fix1b + KL` individual seeds (`4242, 4243, 4244[, 4245]`) |
|---|---:|---:|---:|---:|---|
| **`012_002`** (#1) | 4 | `553,655.84 ± 375.00` | **`522,471.28 ± 36.03`** | **10.4×** | `522,472.28`, `522,498.49`, `522,420.06`, `522,494.28` |
| **`007_001`** (#2) | 3 | `554,394.36 ± 244.19` | **`524,974.64 ± 17.79`** | **13.7×** | `524,968.49`, `524,960.73`, `524,994.68` |
| **`013_010`** (#3) | 3 | `554,801.15 ± 108.24` | **`528,027.20 ± 29.96`** | **3.6×** | `528,015.51`, `528,061.24`, `528,004.85` |
| **`011_003`** (#4) | 3 | `555,170.20 ±  67.66` | **`531,705.40 ± 23.83`** | **2.8×** | `531,732.92`, `531,691.72`, `531,691.56` |
| **`007_003`** (#5) | 3 | `555,375.83 ±  10.14` | **`532,372.61 ± 22.95`** | 0.44× | `532,362.21`, `532,398.92`, `532,356.71` |
| **Pooled `σ_mc` (11 dof)** | **16** | **`228.42`** | **`27.82`** | **8.21×** | All 16 certified `gap ≤ 8.99e-18` |

**Key conclusions from Task 4 (`fix1b + KL`):**
1. **8.21× collapse in library-realisation noise:** Switching from legacy `prod + col003` to `fix1b + pearson_kl_mrad (λ=10)` cuts pooled `σ_mc` from **`228.42`** to **`27.82`** (11 dof) — and cuts `012_002`'s MC noise `10.4×` (`375.0 → 36.0`) and `007_001`'s `13.7×` (`244.2 → 17.8`). The large MC variance in the legacy grid was dominated by random library sampling noise in the 400 legacy 3D polar mass cells (`mass_chi2 ≈ 24.6k`) amplified by the `col003` Gram-diagonal ridge (`reg ≈ 16–23k`).
2. **Top-5 ranking 100% preserved, SNR vastly sharper:** Both mean rankings are identical (`012_002 < 007_001 < 013_010 < 011_003 < 007_003`), while the `#1 vs #2` margin jumps from `738.5` (`3.2 σ_mc`) to **`2,503.4` (`90.0 σ_mc`)** and the top-5 span from `1,720` (`7.5 σ_mc`) to **`9,901` (`356 σ_mc`)**.

### 4b. Legacy `prod` mass rows + `pearson_kl_mrad` λ = 10 (solver diagnostic & mass-row vs regulariser separation)
- Across the **12/16 certified legacy-`prod` KL λ = 10 solves** (`gap ≤ 3.6e-6` or ADMM `gap = 0`, including `007_001_s4242 = 550,280.06` from `m701_cert` `prod_rad10`), pooled `σ_mc` over the 7 matched dof drops only modestly from **`111.41`** (`prod + col003`) to **`89.35`** (`prod + KL λ=10`): `007_001` (2 seeds) `232.6 → 114.1`, `013_010` (3 seeds) `108.2 → 124.0`, `011_003` (3 seeds) `67.7 → 72.1`, `007_003` (3 seeds) `10.1 → 29.3`, `012_002_s4242` `553,257.8 → 548,740.3`.
- **Takeaway:** Replacing the regulariser alone (`col003 → KL λ = 10` on legacy `prod`) gives only a ~20% reduction in `σ_mc`, confirming that **legacy `prod`'s 400 3D polar mass rows (`mass_chi2 ≈ 24.6k`) — not just `col003` — drove the `~228` MC noise**, and that **`fix1b` + KL together** deliver the **`8.21×` collapse to `σ_mc = 27.82`**.
- **Solver finding for Grid v3:** On the 4 remaining legacy-`prod` libraries (`012_002_s4243/44/45`, `007_001_s4244`), `MF-WSEQP` failed to converge within 60 rounds in *both* `mixed` and pure `float64` precision (`gap ~ 7e12`, inflating `kinchi2` by `+400–470`) due to legacy `prod`'s 2,046 collinear dust orbits, and ADMM at `tol = 1e-10` took >2 h/lib (`rerun_kl10_prod_admm5_n13` killed as superseded). By contrast, `fix1b` eliminates the collinear dust degeneracy completely so `MF-WSEQP` certifies 16/16 to `1e-18` in `62–94 s`.

---

## 5. Task 5 — Basin `ps_replicas` retry (COMPLETE)

Script: `experiments/fitstat/node_workspace/dr4std/inference/posterior_scale_jobs/replicas_basin_retry4.sh` (fixes `--perturb -1e-6` → `--perturb=-1e-6`; `replicas_basin.sh` also mirrored).
Job: `ps_rep_retry4_n12` (exit 0, 2026-12-17 15:58 UTC).

All 9/9 basin M/L-perturbed replicas (`seed` + `ml * (1 ± 1e-6)`, production turbo-v3) are now complete:
- **`orblib_012_002` (best model, M_BH 16.5k, 5 replicas, 4 dof):**
  - `b012_s4242` (seed 4242, 0.0): `kinchi2 = 553,257.75` (`d_kin = +0.0`)
  - `b012_s4243` (seed 4243, +1e-6): `kinchi2 = 553,706.53` (`d_kin = +448.8`)
  - `b012_s4244` (seed 4244, −1e-6): `kinchi2 = 553,288.39` (`d_kin = +30.6`)
  - `b012_s4245` (seed 4245, +1e-6): `kinchi2 = 553,179.08` (`d_kin = −78.7`)
  - `b012_s4246` (seed 4246, −1e-6): `kinchi2 = 553,379.96` (`d_kin = +122.2`)
  - **SD = `201.3`** (4 dof).
- **`orblib_005_004` (5.5k, q = 0.28, 2 replicas, 1 dof):**
  - `m005_s4243` (+1e-6): `kinchi2 = 562,247.06` (`d_kin = +63.1` vs legacy grid)
  - `m005_s4244` (−1e-6): `kinchi2 = 562,323.02` (`d_kin = +139.1` vs legacy grid)
  - Pair difference `76.0` → **SD = `53.7`** (1 dof).
- **`orblib_016_010` (55.8k, dy +6.6k, 2 replicas, 1 dof):**
  - `m016_s4243` (+1e-6): `kinchi2 = 559,963.33` (`d_kin = +138.9` vs grid)
  - `m016_s4244` (−1e-6): `kinchi2 = 559,828.64` (`d_kin = +4.2` vs grid)
  - Pair difference `134.7` → **SD = `95.2`** (1 dof).
- **Pooled basin M/L-perturbed σ_mc across all 3 models (6 dof): `170.3`** (consistent with seed-only `rerun_top` σ_mc ≈ 210, confirming that library-realisation noise across the entire posterior basin is ~170–210, not ~2.5–3k, and does not blow up at low q = 0.28 or high M_BH = 55.8k).

---

---

## 6. Task 6 — Multinomial-floor A/B test across all 4 `veldist` datasets & HST `gaussian_core` diagnosis

Following user approval ("AB test the multinomial floor for all relevant datasets"), we tested the parameter-free multinomial variance floor across all four `veldist` histogram datasets (`hst_pm`, `gaia_pm`, `veldist`/MUSE, `rvs`; LVM is a 2-moment Gauss–Hermite dataset and stays untouched):
- `floor_max` (primary): $\sigma^{\rm eff} = \max(\sigma_{\rm veldist}, \sqrt{\max(h, 1/N)/N})$
- `floor_mult` (exact multinomial): $\sigma^{\rm eff} = \max(\sigma_{\rm veldist}, \sqrt{\max(h(1-h), 1/N)/N})$
- `floor_quad` (quadrature sum): $\sigma^{\rm eff} = \sqrt{\sigma_{\rm veldist}^2 + \max(h, 1/N)/N}$

Scripts & figures:
- Node scripts mirrored in `experiments/fitstat/node_workspace/dr4std/multinomial_ab/`: `make_mfloor_input.py`, `ab_score_6models.py`, `ab_resolve_mfloor.py`, `run_ab_resolve.sh`, `ab_hst_emp_vs_veldist.py`.
- Figures (global `~/.matplotlib/matplotlibrc`, no custom `rcParams`) in `experiments/fitstat/figs/multinomial_ab/`:
  - [`fig_a_diag_vs_exact.png`](file:///Users/pesmith/research/veldist/experiments/fitstat/figs/multinomial_ab/fig_a_diag_vs_exact.png)
  - [`fig_b_gaia_radial.png`](file:///Users/pesmith/research/veldist/experiments/fitstat/figs/multinomial_ab/fig_b_gaia_radial.png)
  - [`fig_c_hst_emp_vs_veldist.png`](file:///Users/pesmith/research/veldist/experiments/fitstat/figs/multinomial_ab/fig_c_hst_emp_vs_veldist.png)
  - [`fig_d_imbh_cf01_701.png`](file:///Users/pesmith/research/veldist/experiments/fitstat/figs/multinomial_ab/fig_d_imbh_cf01_701.png)

### 6a. Part 1 — Scoring-only A/B on the 6 production κ models (`mfloor_score6_v4_n11`, exit 0)

| dataset | variant | χ² span (6 models) | 15-pair slope `κ` vs exact `-2lnL` | Pearson `r` vs exact `-2lnL` |
|---|---|---:|---:|---:|
| **`gaia_pm`** | raw `veldist` σ | 12,597.5 | **−0.637** | **−0.313** |
| | **`floor_max`** | 676.3 | **+1.024** | **+0.461** |
| | `floor_mult` | 682.7 | +1.037 | +0.470 |
| | `floor_quad` | 513.2 | **+0.821** | **+0.630** |
| **`veldist` (MUSE)** | raw `veldist` σ | 877.0 | +6.415 | +0.984 |
| | **`floor_max`** | 220.3 | **+1.535** | **+0.985** |
| | `floor_mult` | 239.9 | +1.653 | +0.982 |
| | `floor_quad` | 201.4 | +1.362 | +0.973 |
| **`rvs`** | raw `veldist` σ | 377.2 | *(no exact NLL)* | — |
| | **`floor_max`** | 40.2 (9.4× reduction) | — | — |
| **`hst_pm`** | raw `veldist` σ | 14,027.3 | +4.826 | +0.401 |
| | **`floor_max`** | 1,679.4 | **−0.076** | **−0.367** |
| | `floor_mult` | 1,705.5 | −0.078 | −0.367 |
| | `floor_quad` | 1,337.8 | −0.049 | −0.355 |

- **Formula sensitivity:** `floor_max` and `floor_mult` agree within `1.3%` across all datasets (`h ≪ 1` everywhere in 2D).
- **Gaia radial balance fixed (`fig_b_gaia_radial.png`):** On `004_004 − 016_010`, the inner `350–700″` band drops from **`+12,772`** (`31×` exaggerated vs `+414.5` exact) to **`+752`** (`1.8×`), restoring radial balance against outer `700–2,000″` (`−518` vs `−499` exact).
- **HST PM breaks even under scoring-only:** Flooring HST reduces `κ` from `+4.83` to **`−0.08` (`r = −0.37`)**, flipping the 6-model ranking (`013_010` and `016_010` jump to #1/#2 while exact-NLL best `007_001` drops to #5).

### 6b. HST PM deep-dive: `veldist2d` `prior="gaussian_core"` Gaussianization (`ab_hst_emp_n11`, exit 0)

Testing the 6 saved models directly against the raw empirical 2D histogram (`h_emp` from CSR star kernels) vs `veldist` `PM_2dhist` (`ab_hst_emp_vs_veldist.json`, `hst_smooth_denom_ab.json`, `fig_c_hst_emp_vs_veldist.png`) isolates **two distinct pathologies** in HST PM:

1. **`veldist2d` `prior="gaussian_core"` wipes out HST's real platykurtosis (the smoking gun):**
   - `veldist2d.py:61` sets `SIGMA3_RATE_2D = 0.35` (explicitly commented in source as copied from 1D and uncalibrated for 2D). On HST's sparse `23×23 = 529`-cell grid (`N ≈ 430` stars/bin = `0.8` stars/cell), the 529-dim Occam factor collapses `PM_2dhist` onto the 5-parameter bivariate Gaussian manifold (`2D kurtosis K = E[r⁴]/(E[r²])² = 1.984–1.991`, pure Gaussian = `2.000`, `9,950` worse in exact `-2lnL` than `PM_lap_h0`, and **`67.6×` fake wing excess at `60–75 km/s`** where real stars have `v99.9 = 48.3 km/s` vs `58.1 km/s` in `PM_2dhist`).
   - By contrast, **real unsharpened positive HST stars (`h_emp_unsh = h_emp @ S⁻¹`) AND all 6 Schwarzschild models match each other to 3 significant digits** (`fig_c_hst_emp_vs_veldist.png`, Panel b):
     - `R = 100–200″`: `h_emp_unsh` `K = 1.778`, `P(v > 50) = 0.0096` vs models `K = 1.763–1.778`, `P(v > 50) = 0.0086–0.0101` (vs `veldist` `K = 1.985`, `P(v > 50) = 0.0147`).
     - `R = 200–400″`: `h_emp_unsh` `K = 1.803`, `P(v > 50) = 0.0021` vs models `K = 1.768–1.783`, `P(v > 50) = 0.0016–0.0024` (vs `veldist` `K = 1.985`, `P(v > 50) = 0.0069` = **`3.3×` excess**).
     - Pack v2's newly refit elliptical HST pack (`rebuild_hst_veldist.py:360`, same default `gaussian_core`) has the exact same Gaussianization (`K = 1.9829`).
   - Synthetic `N = 430` platykurtic `veldist2d` benchmark (`K_true = 1.682`, `P(v > 50) = 0`): `gaussian_core` at default `rate = 0.35` gives `K = 1.994, Nσ²/h = 0.044`; weakening `7×` to `rate = 0.05` still gives `K = 1.963, Nσ²/h = 0.10`; `prior="gmrf"` fixes `-2lnL` (`−67/bin`) and variance (`1.36`) but overshoots empty corner cells toward uniform (`K = 2.308`, leptokurtic). Neither existing `veldist2d` prior preserves platykurtosis on `23×23` at `N = 430`.
2. **Neyman sparse-count denominator bias (`0.8` stars/cell) + sharpened negative ringing:**
   - Even against unbiased `h_emp`, Neyman `max(h_emp, 1/N)/N` fails (`κ = +0.034, r = −0.203`) because noisy 0/1/2-count cells dominate the denominator; replacing the denominator with a smooth density (1-step IRLS `h_mod/N` or `vel_den`, standard quadratic NNLS!) or switching to `unsh_emp` (removing `PM_star_sharpened`'s 51% negative ringing) restores positive alignment: `unsh_emp / IRLS` gives `κ = +0.39–0.46, r = +0.59`, `unsh_emp Pearson` gives `κ = +0.55, r = +0.71`, and **`unsh_emp KL` gives `κ = +0.61, r = +0.880`** (matching the exact-NLL ranking). Meanwhile, coarsening `veldist` `PM_2dhist` (`2×2` or `3×3`) still fails (`r = −0.43 / −0.49`) because the numerator itself is Gaussianized.

### 6c. Part 2A — Certified full NNLS re-solve A/B (`mfloor_pair_a_fix1b_n13`, 4/4 certified `gap ≤ 7.2e-17`)

To test `mfloor` cleanly inside DYNAMITE's NNLS solve without the `mass_chi2 = 24.6k` confound of legacy `prod` mass rows (which became 55% of the total objective under `mfloor`), we re-solved `cf01` (100 M☉) and `007_001` (12.3k M☉) with `$W/dynamite-prod-v2` (`9da0f3d`, `mf_wseqp`, `intrinsic_mass_mode = shell_plus_outer_polar` [`fix1b`], KL `λ = 10` on raw vs scaled `λ = 0.5` on `mfloor` to hold `reg / kinchi2` constant). All 4 solves certified to machine precision (`gap = 4.7e-19 .. 7.2e-17`) in `84–155 s` each (`fig_d_imbh_cf01_701.png`):

| dataset | raw `Δχ²_IMBH` | raw `Δ(-2lnL_exact)` | `mfloor` `Δχ²_IMBH` | `mfloor` `Δ(-2lnL_exact)` | `cf01` exact NLL shift (`mfloor − raw`) | `007_001` exact NLL shift (`mfloor − raw`) |
|---|---:|---:|---:|---:|---:|---:|
| **`hst_pm`** | `+2,337.1` | `+72.0` | **`−762.9`** *(sign flip!)* | **`+1,132.5`** | **`+2,349.4` (worse)** | **`+1,288.9` (worse)** |
| **`gaia_pm`** | `−2,199.2` (`103×` inflated) | `−21.4` | **`−54.8`** (**1:1!**) | **`−59.4`** | **`−1,210.6` (BETTER!)** | **`−1,172.6` (BETTER!)** |
| `veldist` (MUSE) | `−88.6` | `−3.4` | `−34.8` | `−13.0` | `+20.0` | `+29.5` |
| `lvm` | `+3.0` | — | `+22.2` | — | — | — |
| `rvs` | `−123.3` | — | `−2.0` | — | — | — |
| **TOTAL (5 ds)** | **`−70.9`** | **`+47.2`** | **`−832.3`** | **`+1,060.1`** | **`+1,158.8`** | **`+145.8`** |

**Decisive A/B verdict:**
1. **Gaia PM:** The multinomial floor is an **unqualified success** on Gaia PM — inside the actual NNLS solve it calibrates `Δχ²_IMBH` to exact `-2lnL` at **1:1** (`−54.8` vs `−59.4`) and genuinely improves the exact per-star Gaia likelihood by **`−1,211` (`cf01`) and `−1,173` (`007_001`)**.
2. **HST PM:** Applying the multinomial floor to `veldist`'s current `gaussian_core` HST `PM_2dhist` is **harmful**: it degrades HST exact `-2lnL` by `+2,349` / `+1,289` and creates a **`1,896`-point sign inversion** (`−762.9` diag opposing IMBH while the exact `-2lnL` of the same weights is `+1,132.5` strongly favouring IMBH), compounded by the 1% `mass_aper` rows tightening SB RMS 4× (`1.93 → 0.51%`) once `χ²_kin` drops 28×.
3. **Recommendation for Grid v3:** Do **NOT** apply `mfloor` blindly to `gaussian_core` HST `PM_2dhist`. Once `veldist2d` replaces `gaussian_core` with a kurtosis-preserving core (e.g. generalized-Gaussian `gg_core`, currently under test in `v2d_core_ab_n13`), re-run this exact 4-solve certified `fix1b` A/B test; alternatively, `statistic: laplace` (already implemented in `dynamite-prod-v2`) completely eliminates both `veldist2d` Gaussianization and diagonal variance shrinkage uniformly across HST, Gaia, and MUSE.

---

## What has not been checked yet
- `cf01` `prod_rad1` and `prod_rad100` (currently running in `audreg_cert_cf01_wseqp_n12`; `prod_rad10` is already certified `gap = 0` on both `cf01` and `m701`, and `prod_rad{1, 10, 100}` are all certified on `m701`).
- The 4 non-converging legacy-`prod` KL libraries (`012_002_s4243/44/45`, `007_001_s4244`, superseded by the 16/16 certified `fix1b` KL `σ_mc = 27.82` + 12/16 certified legacy-`prod` KL `σ_mc = 89.35`).
- Re-testing the multinomial variance floor on HST PM after `veldist2d` replaces `prior="gaussian_core"` with a kurtosis-preserving core (`gg_core`, under evaluation in `v2d_core_ab_n13`).
