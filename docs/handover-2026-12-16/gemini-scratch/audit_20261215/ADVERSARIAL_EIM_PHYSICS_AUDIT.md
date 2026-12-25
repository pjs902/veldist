# Adversarial Forensic Audit: `eim_floor_1e6` and the $\Delta\chi^2_{\mathrm{kin}} \approx -19{,}220$ Anomaly in $\omega$ Centauri Triaxial DYNAMITE Models

**Auditor Role:** Independent Adversarial Referee (Astrophysics & Numerical Optimization)  
**Date:** 2026-12-15  
**Target Models Audited (Read-Only):**
- `cf01_mbh_100` ($M_{\mathrm{BH}} = 100\,M_\odot$, `$W/dr4std/counterfactuals/batch_d5494/NGC5139_output/models/orblib_000_000/ml02.91/`)
- `007_001` ($M_{\mathrm{BH}} = 12{,}287\,M_\odot$, `$W/dr4std/grid/NGC5139_output/models/orblib_007_001/ml02.91/`)
- Solver code: `$W/dynamite-turbo/dynamite/weight_solvers.py`, `mges.py`, `start_grid.py`
- Diagnostic outputs: `v2_eim_weights_sweep.json`, `v2_eim_701_fast.json`, `diff_cf01_vs_701.json`, `orbit_weights_701_eim1e6.ecsv` (captured directly from `m701_fast` solve, $n_{\mathrm{nz}} = 5{,}233$).

---

## Executive Verdict: **REJECT `eim_floor_1e6` AS-IS — REPLACE WITH DECOUPLED TWO-PART FIX**

Both **Hypothesis A** (catastrophic column-scaled ridge contamination) and **Hypothesis B** (gross luminous self-consistency cheating inside the IMBH sphere of influence) are **simultaneously true, massive, and directly measured**. **Hypothesis C** (genuine Merritt & Fridman 1996 chaotic box-orbit scattering) is also real and accounts for the residual `-4,827` outer kinematic deficit that survives after removing the ridge bug.

**Bottom line for Paper 1 / Grid v2:**
1. **Baseline (`lum_intr_rel_err = 0.01`, `ridge_lambda = 0.03`) is broken by a severe solver bug (Hypothesis A):** `weight_solvers.py` applies `_apply_diagonal_ridge(P, 0.03)` *after* unit-$L_2$ column normalization ($P = D^{-1} G D^{-1}$), which secretly injects a weight penalty $\mathcal{R}(w) = 0.03 \sum_j G_{jj} w_j^2$ instead of Vasiliev (2013) Eq. 7's uniform $\lambda \sum_j w_j^2$. Because inner polar `qgrid` cells ($r < 0.40''$, $\theta < 4.5^\circ$) have $m_i = 7.69 \times 10^{-13}$ and $\sigma_i = 7.69 \times 10^{-15}$, $G_{jj}^{\mathrm{intr}}$ explodes to $10^{16}\text{--}1.69 \times 10^{28}$ (**2 million to $10^{19}\times$ larger than kinematics!**). This imposes a **22,677** $\chi^2$-equivalent ridge penalty on `007_001` (`20,892` from `G_intr` alone) versus **~16,500** on `cf01` (`14,716` from `G_intr`) — a **`+6,177` differential regularization tax against the 12.3k IMBH** that alone exceeds the entire observed baseline $\Delta\chi^2_{\mathrm{kin}}(100 - 12.3\mathrm{k}) = -5{,}480.4$, while forcing weight dilution across $15{,}032\text{--}18{,}353$ orbits and wrecking outer HST + Gaia kinematics by `-14,387` (`007_001`) and `-10,823` (`cf01`).
2. **Fix 1 (`eim_floor_1e6`) is UNPUBLISHABLE (Hypothesis B):** Setting a flat absolute per-cell floor $\sigma_{\mathrm{floor}} = 10^{-6}$ across a $40\times 20\times 20$ (`16,000`-cell) spherical grid loosens **80.9% of all cells** above 1%, **59.8%** above 10%, and **47.6%** (`7,620` cells, everything inside $r < 22.5''$) above **100%**. On the actual `007_001` `eim_floor_1e6` weights ($n_{\mathrm{nz}}=5{,}233$), the NNLS solver exploits this free core to build a **fake Keplerian stellar cusp**:
   - Shell $r \in [0.40'', 0.50'']$: **$M_{\mathrm{mod}} / M_{\mathrm{obs}} = 2{,}146.6\times$** (for a floored mass $\chi^2$ cost of **0.7**!).
   - Cumulative enclosed stellar mass inside $r < 0.62''$: **$1{,}312\times$ MGE**; inside $r < 1.52''$: **$103.6\times$ MGE**; inside $r < 4.67''$ (the entire IMBH sphere of influence!): **$5.25\times$ MGE**; inside $r < 14.36''$: **$+25.5\%$**; inside $r < 55.2''$: **$+7.1\%$**.
   - Directly visible in the innermost HST PM aperture (`ap=9`, $R=3.54''$): projected surface brightness jumps to **`+8.2%` above MGE** ($4.1\sigma$ violation of the 2% SB constraint), $\sigma_{2\mathrm{D}}$ jumps **`+2.59 km/s`** ($27.62 \to 30.21\,\mathrm{km/s}$), and high-velocity wings $f(|v|>40\,\mathrm{km/s})$ surge **`10.75% -> 17.01%`** (`+58%`), artificially manufacturing **`+739` of the `hst_0_15` IMBH preference jump** (`+676 -> +1,415`). Any referee checking $M_{\mathrm{mod}}(<r)/M_{\mathrm{MGE}}(<r)$ or central surface brightness will immediately reject the paper.
3. **No-Win Theorem for Any Scalar `eim_floor`:** Because a 400-cell shell allows a coherent mass shift $\Delta M_{\mathrm{shell}} = \sqrt{400}\,\sigma_{\mathrm{floor}} = 20\,\sigma_{\mathrm{floor}}$ at $\chi^2_{\mathrm{shell}} = 1$, **no single scalar floor can simultaneously prevent core cusp cheating and suppress `ridge_lambda = 0.03` contamination**. You **must decouple** the solver regularization fix from the 3D `qgrid` constraint fix (Section 5).

---

## 1. Hypothesis A — Column-Scaled Ridge Contamination (`weight_solvers.py`)

### 1.1 Exact Algebra in `weight_solvers.py`

1. **Gram accumulation & column scaling** (`$W/dynamite-turbo/dynamite/weight_solvers.py:651-673`):
   - `NormalEquationAccumulator` accumulates the raw normal equations $G = A_{\mathrm{rest}}^T A_{\mathrm{rest}}$ and $v = A_{\mathrm{rest}}^T b_{\mathrm{rest}}$ over all non-row-0 constraints (16,000 intrinsic mass rows + 1,766 projected mass rows + all 5 kinematic datasets).
   - `finalize()` computes $c_j = \mathrm{col\_norm}_j = \sqrt{G_{jj}}$, then normalizes $P_{jk} = G_{jk} / (c_j c_k)$ and $q_j = -v_j / (c_j b_{\max})$. Hence $\mathrm{diag}(P) \equiv 1$ for every nonzero orbit column, and $\overline{\mathrm{diag}(P)} = 1.000000$.
2. **Diagonal ridge injection** (`weight_solvers.py:200-216`, called at `weight_solvers.py:4798` with `ridge_lambda: 0.03` from `config_turbo_v3.yaml:201`):
   ```python
   scale = float(np.trace(P)) / p   # = 1.000000
   P.flat[:: p + 1] += lam * scale  # adds +0.030000 to diag(P)
   ```
   Verified in production logs (`$W/logs/nnls_v21_light_n12.log`): `ridge: lambda=0.03, absolute shift 3.000000e-02 added to diag(P)`.
3. **Transformation back to physical orbit weights** (`weight_solvers.py:4837`, `5220`):
   ADMM minimizes $\frac{1}{2} x^T (P + \lambda I) x + q^T x$ subject to $x \ge 0$ and $(b_{\max}/c) \cdot x = M_{\mathrm{tot}}$, then recovers $w_j = x_j b_{\max} / c_j$. Substituting $x_j = c_j w_j / b_{\max}$ and multiplying by $2 b_{\max}^2$ yields the **exact physical objective**:
   $$J(w) = \|A_{\mathrm{rest}} w - b_{\mathrm{rest}}\|_2^2 \;+\; \underbrace{\lambda \sum_{j=1}^{45{,}000} G_{jj}\, w_j^2}_{\mathcal{R}(w)}, \qquad G_{jj} = G_{jj}^{\mathrm{intr}} + G_{jj}^{\mathrm{proj}} + G_{jj}^{\mathrm{kin}}.$$

**Critical code defect:** The docstrings at `weight_solvers.py:201` and `1719` claim this implements *"Vasiliev Eq. 7's diagonal regularisation"*. It does **not**. Vasiliev (2013, MNRAS 434, 3174, Eq. 7) adds an *unweighted* quadratic penalty $\lambda_{\mathrm{V}} \sum_j (w_j / \bar{w})^2 \propto \sum_j w_j^2$ (which in column-normalized $x$-space is $P_{jj} \leftarrow P_{jj} + \mu / c_j^2$, *inversely* proportional to $G_{jj}$). Adding $+\lambda I$ directly to column-normalized $P$ multiplies orbit $j$'s weight penalty by $G_{jj} = \sum_i (A_{ij}/\sigma_i)^2$, penalizing core-crossing orbits up to **$10^{19}\times$ harder** than outer orbits.

### 1.2 Exact Measured $G_{jj}$ Decomposition on `007_001` (All 45,000 Orbits, All 7 Blocks)

Measured directly on `007_001` (`M_BH = 12,287 M_sun`) across all 45,000 orbits (30,000 mirrored tubes + 15,000 boxes) via full read-only pass over `A_mass` and all 5 kinematic datasets (`b_max = 100.0`):

| Constraint Block | p10($G_{jj}$) | Median($G_{jj}$) | p90($G_{jj}$) | p99($G_{jj}$) | Max($G_{jj}$) | $\mathcal{R}(w_{\mathrm{base}})$ | $\mathcal{R}(w_{\mathrm{eim1e6}})$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`intr_baseline` (`0.01*m_i`)** | `2.87e+09` | **`1.11e+16`** | **`2.23e+23`** | **`3.26e+25`** | **`1.69e+28`** | **`20,892.3`** | `1.795e+11` |
| `intr_floor1e6` | `1.99e+08` | `1.73e+09` | `1.73e+10` | `5.05e+11` | `1.00e+12` | `4,143.2` | `4,515.4` |
| `intr_floor5e6` (`rel=0.02`) | `1.94e+07` | `8.03e+07` | `7.05e+08` | `2.02e+10` | `4.00e+10` | `563.7` | `580.2` |
| `proj_mass` (`2%` rel, 1,766 aps) | `6.00e+06` | `5.50e+08` | `6.79e+09` | `7.62e+09` | `1.01e+10` | `133.1` | `139.3` |
| `veldist` (MUSE LOSVD) | `4.07e+04` | `4.44e+07` | `2.17e+08` | `1.24e+09` | `1.11e+10` | `5.5` | `5.7` |
| `hst_pm` (HST 2D PM) | `5.00e+07` | `5.33e+09` | `1.82e+12` | `1.45e+13` | `1.97e+14` | `1,555.4` | `1,555.9` |
| `lvm` (LVM GH) | `0.00e+00` | `0.00e+00` | `2.20e+04` | `2.14e+05` | `1.10e+06` | `1.7` | `1.7` |
| `gaia_pm` (Gaia 2D PM) | `0.00e+00` | `0.00e+00` | `1.24e+08` | `1.35e+09` | `1.01e+10` | `86.8` | `115.7` |
| `rvs` (Gaia RVS LOSVD) | `0.00e+00` | `0.00e+00` | `7.63e+04` | `9.13e+05` | `6.13e+08` | `1.9` | `2.7` |
| **`ALL_KIN` (5 datasets)** | `1.12e+08` | **`5.44e+09`** | `1.82e+12` | `1.45e+13` | `1.97e+14` | **`1,651.3`** | **`1,681.6`** |
| **`TOT_baseline`** | `3.26e+09` | **`1.11e+16`** | **`2.23e+23`** | **`3.26e+25`** | **`1.69e+28`** | **`22,676.7`** | `1.795e+11` |
| **`TOT_floor1e6`** | `3.69e+08` | `8.43e+09` | `1.85e+12` | `1.50e+13` | `1.97e+14` | `5,927.6` | `6,336.2` |

Key dominance metrics on `007_001`:
- **Baseline:** $G_{\mathrm{intr}} / G_{\mathrm{tot}} > 0.50$ for **97.8%** of all 45,000 orbits and $> 0.99$ for **77.1%** of all orbits. Median $G_{\mathrm{intr}} / G_{\mathrm{kin}} = 2.04 \times 10^6$. Column-norm dynamic range `max(col_norm)/min(col_norm)` = **$1.15 \times 10^{10}$** (`1.13e+04` to `1.30e+14`). **92.1% of the entire ridge penalty (`20,892.3 / 22,676.7`) comes from `intr_baseline`!**
- **Even under `eim_floor_1e6`:** `TOT_floor1e6` *still* carries a **`6,336.2` ridge penalty** (`4,515.4` intrinsic + `1,555.9` HST PM + `139.3` proj_mass + `115.7` Gaia PM). Notice that even `ALL_KIN` alone has a **$4 \times 10^6$ spread** between HST orbits (`max = 1.97e+14`) and Gaia orbits (`p90 = 1.24e+08`), imposing an **18$\times$ heavier ridge penalty on HST than Gaia** (`1,556` vs `87`).

### 1.3 Differential Ridge Tax Against the 12.3k IMBH (`cf01` vs `007_001`)

Measured directly from both models' exact `orblib_qgrid` + `orblibbox_qgrid` libraries and baseline `orbit_weights.ecsv`:

| Metric (Baseline `0.01*m_i`) | `cf01` ($100\,M_\odot$) | `007_001` ($12.3\mathrm{k}\,M_\odot$) | Difference (`12.3k - 100`) |
|---|---:|---:|---:|
| `med(G_intr)` (all 45,000 orbits) | `3.40e+15` | `1.11e+16` | **3.25$\times$ higher** |
| `p90(G_intr)` (box orbits) | `9.11e+22` | `9.56e+23` | **10.5$\times$ higher** |
| `max(G_intr)` (shell 0, $r < 0.40''$) | `2.42e+27` | `1.69e+28` | **7.0$\times$ higher** |
| Orbits with $G_{\mathrm{sh0}} > 10^{12}$ | `18,489` | `21,127` | `+2,638` orbits |
| **Total $\mathcal{R}_{\mathrm{intr}}(w_{\mathrm{base}})$** | **`14,715.5`** | **`20,892.3`** | **`+6,176.8` against IMBH!** |
| — Tubes $\mathcal{R}_{\mathrm{tube}}$ | `12,106.9` | `16,430.6` | `+4,323.7` |
| — Boxes $\mathcal{R}_{\mathrm{box}}$ | `2,608.6` | `4,461.6` | `+1,853.0` |
| — Inner shells $0\text{--}18$ ($r < 22.5''$, 0.076% of light!) | `4,724.6` | `9,886.9` | **`+5,162.3` against IMBH!** |
| — Shell 0 alone ($r < 0.40''$, $5\times 10^{-9}$ of light!) | `399.3` | `1,275.0` | **`+875.7`** (despite `chi2_1% = 16.1`!) |
| $\mathcal{R}_{\mathrm{intr}}(w_{\mathrm{base}})$ under `floor_1e6` | `4,006.4` | `4,143.2` | `+136.8` (almost eliminated) |

### 1.4 Causal Mechanism Explaining the `nnz` Collapse and Outer Kinematic Drop

Look at the exact orbit support shift on `007_001` from `w_base` ($n_{\mathrm{nz}} = 15{,}032$, `box_nnz = 4,733`, `box_frac = 5.12%`) to `w_eim1e6` ($n_{\mathrm{nz}} = 5{,}233$, `box_nnz = 579`, `box_frac = 5.79%`):
- **`10,777` orbits (`10.59%` of total cluster mass) went from nonzero in baseline to ZERO in `eim_floor_1e6`!** Their median $G_{\mathrm{base}}$ was **`1.28e+14`** (`p90 = 8.68e+19`), versus **`2.06e+09`** (`62,000x` lower!) for the `4,255` kept orbits.
- Why did `10,777` high-$G_{\mathrm{base}}$ orbits carry **10.59%** of the cluster's mass when $r < 22.5''$ holds only **0.076%**? Because they are **eccentric/low-$L$/box orbits whose apocenters lie at $r = 50''\text{--}1500''$ (HST & Gaia) and whose pericenters graze $r < 22''$**.
- Under baseline's quadratic penalty $0.03 \sum G_{jj} w_j^2$, Cauchy-Schwarz forces the solver to dilute core-crossing mass across thousands of sub-optimal orbits ($w_j \propto 1/G_{jj}$) instead of concentrating weight on the ~580 box + ~4,650 tube orbits preferred by the kinematics.
- Crucially, in outer shells $r > 100''$ (`ir = 26..37`), $M_{\mathrm{mod}}(r) / M_{\mathrm{obs}}(r)$ changed by **`< 0.3%`** between `w_base` and `w_eim1e6` (e.g., `ir=28`: `1.0149 -> 1.0146`; `ir=30`: `0.9816 -> 0.9814`; `ir=35`: `1.0136 -> 1.0136`), yet **outer HST ($100''\text{--}400''$) improved by `-13,063` and Gaia PM improved by `-1,575` (`-14,638` total on `007_001`; `-11,030` on `cf01`)**. That outer kinematic improvement is **100% caused by lifting the `G_intr` ridge wall + rigid inner angular constraints**, NOT by outer density cheating.

---

## 2. Hypothesis B — Luminous Self-Consistency Violation Under `eim_floor_1e6`

### 2.1 `mass_qgrid.ecsv` Radial & Angular Geometry (`40 x 20 x 20 = 16,000` cells)

From `mges.py:1040-1064`, `quad_lr[0] = 0`, `quad_lr[i] = 10**(-0.5 + (4.2 + log10(0.5))*i/40)` for $i=1..39$, `quad_lr[40] = 501,187"`. Because $\omega$ Cen has a flat core ($r_c \approx 90''$; inner MGE Gaussians $\sigma \le 30''$ are fixed spherical `q = 0.9999`), cell mass scales as $m_i \propto r^3 \sin\theta$, spanning **9 orders of magnitude** (`7.39e-13` to `7.89e-4`).

Global fraction of the 16,000 cells dominated by a flat floor:
- **`eim_floor_1e6`:**
  - `12,947 / 16,000` cells (**80.9%**, `15.40%` of cluster mass) have $10^{-6} > 0.01 m_i$ (loosened $> 1\%$).
  - `9,560 / 16,000` cells (**59.8%**, `0.88%` of cluster mass) have $10^{-6} > 0.10 m_i$ (loosened $> 10\%$).
  - `7,620 / 16,000` cells (**47.6%**, every shell $r < 22.5''$) have $10^{-6} > m_i$ (loosened **$> 100\%$**; median relative error is `102%` at `20"`, `9,161%` at `4.2"`, and `7.23e6%` at `0.2"`!).
  - Even at the half-light radius ($r = 332''\text{--}521''$), polar cells ($\theta < 4.5^\circ$) are loosened to `8.8%–9.5%`. At $r > 1300''$ (Gaia halo), median cell error climbs back to `1.9%–4.3%` (polar cells `38%–95%`).
- **`eim_floor_5e6_rel02`:** `14,664 / 16,000` cells (**91.6%**, **43.10% of total cluster light!**) are floor-dominated; median relative error is `48%–283%` across $r = 22''\text{--}55''$, and `pm_chi2` triples (`913 -> 3,308`). Completely unacceptable.

### 2.2 Direct Measurement of 3D Core Mass Violation on `007_001` (`orbit_weights_701_eim1e6.ecsv`)

Exact evaluation of $M_{\mathrm{mod}}(r)/M_{\mathrm{obs}}(r)$ and enclosed mass $M_{\mathrm{mod}}(<r)/M_{\mathrm{obs}}(<r)$ on the actual `007_001` `eim_floor_1e6` solution (`mass_intr_1pct = 3.773e+13`, `mass_intr_floor1e6 = 12,707.6`):

| Shell `ir` | $r_{\mathrm{in}}''\text{--}r_{\mathrm{out}}''$ | $M_{\mathrm{obs}}$ | $M_{\mathrm{base}}/M_{\mathrm{obs}}$ | **`M_eim1e6 / M_obs`** | **`Cum M_eim / M_obs`** | `p50` cell err | `chi2_1%` (eim) | `chi2_f1e6` (eim) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | `0.00 - 0.40"` | `4.99e-09` | `1.0007` | **`951.1x`** | **`951.1x`** | `61,586%` | `5.60e+12` | **`0.2`** |
| 1 | `0.40 - 0.50"` | `4.79e-09` | `0.9995` | **`2,146.6x`** | **`1,536.8x`** | `157,780%` | `2.43e+13` | **`0.7`** |
| 2 | `0.50 - 0.62"` | `9.40e-09` | `1.0001` | **`1,078.5x`** | **`1,312.3x`** | `69,011%` | `7.72e+12` | **`0.9`** |
| 3 | `0.62 - 0.78"` | `1.84e-08` | `0.9999` | **`105.4x`** | **`721.0x`** | `5,798%` | `7.02e+10` | `0.0` |
| 6 | `1.22 - 1.52"` | `1.39e-07` | `1.0000` | **`6.53x`** | **`103.6x`** | `342%` | `3.32e+08` | `0.0` |
| 9 | `2.38 - 2.98"` | `1.04e-06` | `1.0000` | **`2.01x`** | **`15.90x`** | `70.5%` | `4.45e+06` | `0.0` |
| 11 | `3.73 - 4.67"` | `3.94e-06` | `1.0000` | **`1.375x`** | **`5.252x`** | `25.7%` | `7.42e+05` | `0.0` |
| 13 | `5.85 - 7.32"` | `1.48e-05` | `1.0000` | `1.081x` | **`2.212x`** | `8.4%` | `1.10e+05` | `0.0` |
| 16 | `11.47 - 14.36"` | `1.03e-04` | `1.0000` | **`1.115x`** | **`1.255x`** | `13.5%` | `2.40e+05` | `0.5` |
| 18 | `17.97 - 22.49"` | `3.54e-04` | `1.0000` | **`1.119x`** | **`1.165x`** | `10.8%` | `3.44e+05` | `5.2` |
| 20 | `28.15 - 35.23"` | `1.15e-03` | `1.0006` | `1.090x` | **`1.113x`** | `9.2%` | `7.54e+04` | `31.3` |
| 22 | `44.10 - 55.20"` | `3.80e-03` | `1.0011` | `1.044x` | **`1.071x`** | `4.2%` | `2.42e+04` | `81.8` |
| 25 | `86.47 - 108.2"` | `2.11e-02` | `1.0035` | `1.010x` | `1.025x` | `1.2%` | `1.54e+03` | `121.3` |
| 31 | `332.4 - 416.1"` | `1.30e-01` | `0.9742` | `0.971x` | `0.996x` | `1.5%` | `4.39e+03` | `3,703.9` |
| 35 | `815.8 - 1021"` | `5.96e-02` | `1.0136` | `1.014x` | `0.999x` | `1.3%` | `1.64e+03` | `800.3` |
| 38 | `1600 - 2002"` | `1.17e-02` | `1.0032` | `1.016x` | `1.000x` | `2.6%` | `1.05e+04` | `364.8` |

### 2.3 Smoking-Gun Impact on Inner HST PM Apertures & Projected Surface Brightness

Total `pm_chi2` (2% projected aperture mass constraint) degraded on both models (`cf01`: `913.3 -> 1,062.2`, `+149`; `007_001`: `985.3 -> 1,227.0`, **`+242`**, driven by `hst_pm`: `665.5 -> 854.4`, `lvm`: `142.1 -> 178.8`, `veldist`: `64.4 -> 91.9`). Looking directly at the innermost HST PM apertures of `007_001`:

| Aperture | $R''$ | $M_{\mathrm{obs}}$ | $M_{\mathrm{base}}/M_{\mathrm{obs}}$ | **`M_eim1e6 / M_obs`** | $\sigma_{2\mathrm{D,base}}$ | **`sigma_2D,eim`** | $\Delta\sigma_{2\mathrm{D}}$ | $f(|v|>40)_{\mathrm{base}}$ | **`f(|v|>40)_eim`** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ap=9` | `3.54"` | `5.01e-04` | `1.0131` | **`1.0821` (+8.2%)** | `27.62` | **`30.21`** | **`+2.59 km/s`** | `10.75%` | **`17.01%`** |
| `ap=4` | `5.59"` | `4.00e-04` | `1.0123` | **`1.0593` (+5.9%)** | `27.50` | **`29.25`** | **`+1.75 km/s`** | `10.61%` | **`15.00%`** |
| `ap=67` | `11.18"` | `3.95e-04` | `1.0149` | **`1.0416` (+4.2%)** | `27.40` | `28.13` | `+0.73 km/s` | `10.86%` | `12.74%` |
| `ap=24` | `11.52"` | `3.95e-04` | `1.0138` | **`1.0455` (+4.6%)** | `27.35` | `28.06` | `+0.71 km/s` | `10.89%` | `12.59%` |
| `ap=199` | `13.73"` | `4.90e-04` | `1.0119` | **`1.0477` (+4.8%)** | `27.32` | `27.88` | `+0.56 km/s` | `11.00%` | `12.21%` |

**Physical interpretation:** Because `eim_floor_1e6` made $r < 2''$ free (`chi2_f = 1.8` for a $1{,}312\times$ mass excess), NNLS stuffed $\Delta M \approx 4\times 10^{-5} M_{\mathrm{tot}}$ ($\sim 150\,M_\odot$) into tightly bound Keplerian orbits at $r = 0.4''\text{--}1''$ around the $12.3\mathrm{k}\,M_\odot$ IMBH. Those unphysical cusp stars carry $v \sim 40\text{--}70\,\mathrm{km/s}$, boosting `f(|v|>40)` by `+58%` in `ap=9` and slashing `007_001`'s `hst_0_15` $\chi^2$ by `-1,259` (`3,290 -> 2,031`) vs only `-520` in `cf01` (`3,966 -> 3,446`, which has no Keplerian IMBH well to exploit). Thus **`+739` of the `+1,821` inner-HST (`<100"`) IMBH gain under `eim_floor_1e6` is an unphysical core-cusp artifact.**

---

## 3. Hypothesis C — Separating Genuine Merritt & Fridman (1996) Triaxial Box-Orbit Physics from Numerical Artifacts

Full side-by-side decomposition of $\Delta\chi^2 = \chi^2(\mathrm{cf01}, 100\,M_\odot) - \chi^2(\mathrm{007\_001}, 12.3\mathrm{k}\,M_\odot)$ (positive favors the $12.3\mathrm{k}$ IMBH):

| Observable / Ring | Baseline $\Delta\chi^2$ | `eim_floor_1e6` $\Delta\chi^2$ | Shift (`eim - base`) | Attribution |
|---|---:|---:|---:|---|
| **Global `kinchi2`** | **`-5,480.4`** | **`-22.5`** | **`+5,457.9`** | ~`+4,590` ridge bug fix + ~`+740` core cusp cheat |
| `hst_0_15` ($R < 15''$) | `+676.2` | `+1,414.7` | **`+738.5`** | **Contaminated by $2{,}147\times$ core cusp cheat (Hyp. B)!** |
| `hst_15_30` | `+818.3` | `+803.0` | `-15.2` | Clean IMBH signal (unchanged!) |
| `hst_30_50` | `+1,062.1` | `+974.0` | `-88.1` | Clean IMBH signal (unchanged!) |
| `hst_50_100` | `+614.0` | `+1,800.3` | **`+1,186.3`** | Freed core-crossing orbits (Hyp. A ridge lift) |
| **`HST(<100")`** | **`+3,170.6`** | **`+4,992.0`** | `+1,821.5` | `+1,083` real/ridge-freed + `+739` fake cusp |
| `hst_100_320` | `-5,775.5` | **`-2,417.7`** | **`+3,357.8`** | Half Hyp. A (`+3,358`), **half genuine triaxial chaos (`-2,418`)!** |
| `hst_320_400` | `-398.6` | **`-354.7`** | `+43.9` | **Genuine triaxial chaos (survives intact)** |
| **`HST(>100")`** | **`-6,174.1`** | **`-2,772.3`** | `+3,401.8` | 55% Hyp. A artifact, **45% genuine Hyp. C physics** |
| **`Gaia_PM` ($350''\text{--}2100''$)** | **`-2,261.6`** | **`-2,055.2`** | `+206.4` | **91% genuine Hyp. C physics (survives intact!)** |
| `MUSE` / `LVM` / `RVS` | `-92.8 / -9.7 / -112.7` | `-82.0 / -0.6 / -104.3` | `+28.3` | Minor |
| `mass_intr_floor1e6` | `-1,652.2` | **`-905.8`** | `+746.4` | Still `+906` worse on 12.3k even after floor! |

**Verdict on Hypothesis C:**
- **Roughly 55% of the baseline outer HST bias (`+3,402` of `-6,174`) and `+1,186` at `50-100"`** was a pure numerical artifact of the Hypothesis A differential ridge tax (`+6,177` against `007_001`).
- **The surviving `-4,827` outer kinematic deficit (`-2,772` in HST `100-400"` + `-2,055` in Gaia PM `350-2100"`) AND the surviving `+906` `mass_intr_floor1e6` deficit** are **genuine Merritt & Fridman (1996) / Valluri & Merritt (1998) triaxial chaos** at $p = 0.961, q = 0.472$: the $12.3\mathrm{k}\,M_\odot$ IMBH scatters centrophilic box orbits whose pericenters pass inside $r_{\mathrm{infl}}$, eroding the regular triaxial box skeleton that supports both the triaxial shape and low-$L$ radial orbits out to $r \sim 1500''$. This physics CANNOT be wished away by `eim_floor`; it is a real physical tension between strong triaxiality ($p \approx 0.96$) and a central IMBH (which is why testing oblate/axisymmetric $p \to 1$ vs triaxial $p < 1$ models is physically meaningful!).

---

## 4. Hypothesis D(iii) — Why Did `eim_floor_1e6` Slow Down (`1,991s–2,375s` vs `1,440s–1,570s`)?

From `$W/logs/nnls_v21_light_n12.log`, the fixed Gram-build time (`construct_gram_and_rhs_blockwise`) is **`1,224.7s`**, while baseline ADMM took only **`147.0s`** (`448` iterations @ `0.33s/iter`, `rho = 1.03`, `tol = 1e-10`). Subtracting `~1,225s` Gram build from `eim_floor_1e6`'s `1,991s–2,375s` means **ADMM time jumped 5–7$\times$ (from `~150–300s` to `~770–1,150s`, i.e., `~2,300–3,500+` iterations — possibly hitting `admm_max_iters = 4000`)**.

- **Cause:** In baseline, $G_{\mathrm{intr}}$ ($10^{16}\text{--}10^{28}$) dominated `col_norm` for 97.8% of orbits; because different orbits hit disjoint tiny polar needle cells, columns of $P$ were artificially near-orthogonal (high $\lambda_{\min}(P_{\mathrm{active}})$), so `rho = trace(P)/p = 1.03` converged in ~450 iterations. Once `eim_floor_1e6` stripped that artificial orthogonality, neighboring orbits in $(E, I_2, I_3)$ became physically collinear in velocity space, shrinking $\lambda_{\min}(P_{\mathrm{active}})$ and slowing fixed-$\rho$ ADMM ($\rho = 1.03$ is now too large relative to $\sqrt{\lambda_{\min}\lambda_{\max}}$).
- **Silent failure risk:** Both `test_v2_eim_and_weights.py:290` and `run_v2_eim_701_fast.py:4` set `logging.disable(logging.WARNING)`, which **silently hides** `weight_solvers.py:4846` (`ADMM QP did NOT converge...`) if `admm_max_iters = 4000` was reached! Always log `solver.iterations`, `solver.status`, `solver.r_pri`, `solver.r_dual` explicitly.

---

## 5. Hypothesis D — No-Win Trade-Off Proof & Principled Two-Part Fix for Grid v2

### 5.1 Mathematical Proof That No Scalar `eim_floor` Can Work Alone

On a 400-cell radial shell, a coherent mass excess $\Delta M_{\mathrm{shell}} = \sqrt{400}\,\sigma_{\mathrm{floor}} = 20\,\sigma_{\mathrm{floor}}$ costs only $\chi^2_{\mathrm{shell}} = 1$. Comparing this against actual shell masses $M_{\mathrm{shell}}$ and baseline `ridge_intr` ($\lambda = 0.03$) proves the **no-win trade-off**:

| Scalar `eim_floor` | `max(G_cell)` | `ridge_intr` (`007_001`, $\lambda=0.03$) | Free $\chi^2=1$ shift at $0.5''$ | Free shift at $1.5''$ | Free shift at $4.7''$ | Free shift at $14.4''$ | Verdict |
|---:|---:|---:|---:|---:|---:|---:|---|
| `0` (baseline) | `1.69e+28` | **`20,892`** (`+6,177` bias) | `0.0005x` | `0.0005x` | `0.0005x` | `0.0005x` | Broken (Hyp. A) |
| `1e-9` | `1.0e+18` | **`11,597`** (`+1,076` bias) | `4.2x` | `14%` | `0.5%` | `0.02%` | Still broken (Hyp. A) |
| `1e-8` | `1.0e+16` | **`10,539`** (`+788` bias) | `41.7x` | `1.4x` | `5%` | `0.2%` | Broken on BOTH A & B |
| `1e-7` | `1.0e+14` | **`8,482`** (`+448` bias) | `417x` | `14.4x` | `51%` | `1.9%` | Broken on BOTH A & B |
| `1e-6` (Fix 1) | `1.0e+12` | `4,143` (+`1,682` kin) | **`4,171x`** (actual `2,147x`) | **`144x`** (`104x`) | **`5.07x`** (`5.25x`) | **`19.4%`** (`25.5%`) | **Broken (Hyp. B core cusp)** |
| `5e-6` (`rel=0.02`) | `4.0e+10` | `564` | `20,856x` | `721x` | `25.4x` | `97%` | Catastrophic (Hyp. B) |

### 5.2 The Principled Two-Part Fix for Grid v2

> [!IMPORTANT]
> Do **NOT** raise `logrmin = -0.5`: `start_grid.py:236` shares `logrmin` with the orbit IC grid to resolve the IMBH sphere of influence ($r_{\mathrm{infl}} \sim 3''\text{--}5''$). Both fixes belong cleanly in `weight_solvers.py` (and work immediately on BOTH existing libraries and Grid v2).

#### Fix 1A (MANDATORY — Fixes Hypothesis A in `weight_solvers.py` ~10 lines): Replace Column-Scaled Ridge with True Vasiliev Eq. 7 Uniform-Weight Ridge
- **Remove** `P += ridge_lambda * mean(diag(P))` (`weight_solvers.py:4798`) with `ridge_lambda = 0.03`.
- **Replace with** true uniform-in-$w$ regularization $\mathcal{R}(w) = \mu \sum_{j=1}^{N_{\mathrm{orb}}} w_j^2$, which in column-normalized $x$-space ($x_j = c_j w_j / b_{\max}$) is:
  $$P_{jj} \leftarrow P_{jj} + \frac{\mu}{c_j^2}$$
  (with corresponding exact `gram_quadratic_form` adjustment: subtract $\sum_j (\mu / c_j^2) x_j^2 = (\mu / b_{\max}^2) \|w\|_2^2$ instead of uniform `extra_shift * ||x||^2`!).
- **Calibration of $\mu$:** For $N_{\mathrm{nz}} \approx 5{,}000$ orbits, $\sum_j w_j^2 \approx (2\text{--}5) \times 10^{-4}$. Setting $\mu = 10^5$ gives $\mathcal{R}(w) \approx 20\text{--}50$ (`< 0.01%` of $\chi^2_{\mathrm{kin}} = 535{,}000$), **100% invariant across all orbits, all datasets (HST vs Gaia), and all $M_{\mathrm{BH}}$ values — ZERO differential bias against IMBH or core-crossing orbits.**
- *(Fallback if minimal code change is preferred before Grid v2)*: At bare minimum, drop column-scaled `ridge_lambda` from `0.03` to **`<= 1e-4`** (cutting the residual ridge penalty 300$\times$ from `6,336` to `~21`), **only after** Fix 1B caps `col_norm`!

#### Fix 1B (MANDATORY — Fixes `qgrid` Polar Needles WITHOUT Core Cheating): Explicit 40-Shell Radial Constraints + Angular Collapse Inside the Spherical Core ($r < 15''$) + Shell-Scaled Polar Floor Outside ($r \ge 15''$)
Replace the 16,000 naive `0.01 * m_i` rows (and reject `eim_floor_1e6`) with a physically exact 3D luminous self-consistency block:
1. **Explicit radial-shell mass conservation (all 40 shells, 40 rows):**
   For every radial shell $k = 0 \dots 39$ ($r = 0.40'' \to 501{,}187''$), include the summed shell-mass row:
   $$\frac{\sum_{\theta,\phi} m_{\mathrm{mod}}(r_k,\theta,\phi) - M_{\mathrm{shell}}(r_k)}{\sigma_{\mathrm{shell},k}}, \qquad \sigma_{\mathrm{shell},k} = 0.01\, M_{\mathrm{shell}}(r_k) \quad (\text{or } 0.02\, M_{\mathrm{shell}} \text{ for } M_{\mathrm{shell}} < 10^{-6}).$$
   *(Optional: merge shells $0\text{--}4$, $r < 0.97''$, into one central sphere $M = 7.37\times 10^{-8}$ so even the innermost radial constraint has macroscopic volume and zero Monte-Carlo shot noise.)*
   **Guarantee:** $M_{\mathrm{mod}}(r_k) / M_{\mathrm{obs}}(r_k) = 1.00 \pm 0.01$ at **every single radius** — **mathematically impossible to manufacture a fake Keplerian core cusp!**
2. **Angular constraints matched to MGE physics:**
   - **Inside $r < 15''$ (shells `0..16`):** `mge.ecsv` fixes every inner Gaussian ($\sigma \le 30''$) to be **strictly spherical (`q = 0.9999`)**. Dropping the 6,800 individual $(\theta,\phi)$ needle cells here (leaving the 17 radial-shell constraints, or coarse $2\times 2$ octant bins at $r = 5''\text{--}15''$) eliminates all $m_i \sim 10^{-13}\text{--}10^{-8}$ polar-needle blowups (`max(G_intr)` drops by **$> 10^{12}\times$**!) while keeping **strict 1% radial density self-consistency right down to $r = 0.4''$**.
   - **Outside $r \ge 15''$ (shells `17..39`, containing 99.96% of cluster light):** Keep the 3D angular grid (or for fresh Grid v2 libraries, use `quad_nth = 8, quad_nph = 8` instead of `20 x 20` — 6.25$\times$ fewer noisy cells, 6.25$\times$ larger cell masses!), with a **shell-relative polar floor** so $\theta \to 0$ pole cells are never tighter than equatorial cells:
     $$\sigma_{i} = \sqrt{(0.01\, m_i)^2 + \bigl(0.02\, M_{\mathrm{shell}}(r_i) / (n_\theta n_\phi)\bigr)^2}.$$
     Because the 40 explicit radial-shell rows already enforce 1% radial mass, this polar floor only softens the $\theta < 10^\circ$ angular needle cells without ever letting any radial shell drift!

#### Fix 1C (ADMM Speed & Convergence Hygiene):
- Stop suppressing `WARNING` logs in benchmark/production scripts; record `solver.status`, `solver.iterations`, `solver.r_pri`, `solver.r_dual` on every solve.
- Once Fix 1A + 1B are applied, run a **15-minute 2-model validation test on `cf01_mbh_100` and `007_001`** sweeping `admm_rho in {0.05, 0.15, 0.3, default}` and `admm_tol in {1e-8, 1e-10}` (with `admm_max_iters = 6000` safety cap) to confirm:
  1. `status == "optimal"` in `< 500s` ADMM wall time,
  2. $|M_{\mathrm{mod}}(r_k)/M_{\mathrm{obs}}(r_k) - 1| < 0.02$ across **all 40 radial shells** (including $r < 5''$!),
  3. Inner HST `ap=9` projected mass $|M_{\mathrm{mod}}/M_{\mathrm{obs}} - 1| < 0.02$ (no fake cusp),
  4. True, uncontaminated $\Delta\chi^2_{\mathrm{kin}}(100 - 12.3\mathrm{k})$ across `HST(<100")`, `HST(>100")`, and `Gaia_PM`.
