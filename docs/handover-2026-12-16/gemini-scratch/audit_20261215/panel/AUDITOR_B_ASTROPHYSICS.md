# Independent Referee Report — Auditor B (Astrophysics & Triaxial Schwarzschild Dynamics)

**Role:** Independent Senior Referee (Globular Cluster Dynamics, IMBHs, Triaxial Schwarzschild Modeling)  
**Date:** 2026-12-15  
**Scope:** Strictly read-only forensic audit of local and MPCDF (`astro-node-11`, `astro-node-13`) primary data products, orbit libraries (`orblibbox.dat_orbclass.out`, `orblibbox_qgrid.dat`, `orblib_qgrid.dat`, `beginbox.dat`, `orblibbox.log`), weight solutions (`orbit_weights.ecsv`, `mass_qgrid.ecsv`), full production grid (`dr4std/grid/NGC5139_output/all_models.ecsv`, `N = 153` completed), counterfactuals (`batch_d5494`), Goold et al. (2026, `arXiv:2612.17784`), `dynamite_analysis/escape.py`, and `kamann_logistic_ml.py`.

---

## Executive Referee Verdict

**Overall Recommendation (if submitted as currently framed): MAJOR REVISION / REJECT-AND-RESUBMIT.**

This project has assembled the most comprehensive 3D kinematic dataset ever brought to bear on $\omega$ Centauri (1,406 HST PM 2D histograms, 69 Gaia DR4 PM 2D histograms, 166 MUSE LOSVDs, 107 LVM velocities, 18 Gaia RVS LOSVDs, plus the Goold+26 JWST/NIRSpec fast-star sample) inside a genuinely verified, frame-consistent DYNAMITE pipeline. **However, three core astrophysical/dynamical flaws in the current modeling setup would be fatal under a knowledgeable ApJ or Nature referee:**

1. **Global triaxial `kinchi2` has a massive, proven systematic bias (`Δkinchi2 ~ +5,500 to +10,000`) AGAINST central IMBHs (`M_BH >= 3,000 Msun`)** caused by the coupling of **Merritt & Fridman (1996) central-BH box-orbit chaotic scattering** at `r = 80"–213"` with DYNAMITE's **un-floored 1% (`lum_intr_rel_err = 0.01`) 16,000-cell 3D intrinsic mass constraint**. Inside `R < 100"`, the `12.3k Msun` IMBH *improves* HST PM by `Δchi2 = −3,171` (`−97/bin` inside `15"`), yet loses globally by `+5,480` because chaotic box scattering + inner angular mass-cell noise destroys the fit at `R = 100"–2000"`. Claiming *"bulk kinematics alone do not detect / disfavor an IMBH"* from global triaxial `kinchi2` is **scientifically invalid**.
2. **The production grid's constant-$M/L$ assumption forces the optimizer to abuse the sBH subcluster as a fake radial $M/L(r)$ gradient**, driving `mscale-sbh -> 2.0` and `rscale-sbh -> 0.55–0.72` to an **astrophysically impossible central sBH density of `1.14–2.58 × 10^6 Msun/pc^3`** (`344–778×` the central stellar density $\rho_{0,\star} = 3{,}314\ M_\odot\text{ pc}^{-3}$!). Such a hyper-dense `92k Msun` sBH subcluster **cannot coexist** with a `15k–30k Msun` IMBH over 12 Gyr (3-body IMBH–sBH hardening ejects sBHs), and it artificially inflates $v_{\rm esc}(0)$ by **`+8.60 km/s`** (69% of the `74.4` vs `62.0 km/s` gap), falsely binding 8 of the 12 fast stars. Combined with missing Milky Way tidal truncation (`−3.1 to −3.4 km/s`), 2D `z=0` projection (`−34–40%` bias), and a binary `2σ` hard cliff (`−20%` bias), the current joint fast-star IMBH bounds are **unpublishable as-is**.
3. **The `R = 150–700"` dispersion overshoot and outer Gaia `sigR` virial wall (`+10–15%` to `2100"`) are caused by THREE distinct physical effects — NOT radial $M/L(r)$ alone:** (i) radial $M/L(r)$ excess in the outskirts (`M_* = 3.81e6 Msun`), (ii) **partial energy equipartition between HST faint main-sequence stars (`~0.55 Msun`) and MUSE/LVM/Gaia RGB stars (`~0.80 Msun`)** (`+3–6%` dispersion offset at identical radii `R = 150–320"`!), and (iii) **Milky Way tidal stripping of radial orbits** beyond `R ~ 1000"` (producing `sigT/sigR = 1.05–1.16` that isolated-potential DYNAMITE cannot reach).

---

## Verdict 1: Forensic Resolution of the `cf01_mbh_100` Bombshell

### 1.1 Empirical Facts (Direct Remote + Local Verification)

Comparing `007_001` (`M_BH = 12,287 Msun`) vs `cf01_mbh_100` (`M_BH = 100 Msun`) at **bit-identical** `(mscale-sbh = 1.961, rscale-sbh = 0.721, q = 0.4723, p = 0.9612, u = 0.9997, ml = 2.9149)` and identical physics configs (`diff config_turbo_v3.yaml batch_d5494/config_cf.yaml` confirms zero physics, chunking, seed, or `input_directory` differences):

| Region / Component | `007_001` (`12.3k`) | `cf01` (`100`) | $\Delta\chi^2$ (`cf01 − 701`) | Physical Direction |
|---|---:|---:|---:|---|
| HST PM `0–15"` (7 bins) | 3,290.3 (`19.37 km/s`) | 3,966.5 (`19.01 km/s`) | **`+676.1`** (`+96.6/bin`) | **IMBH strongly preferred** (data `20.43 km/s`) |
| HST PM `15–30"` (17 bins) | 8,641.6 (`19.29 km/s`) | 9,459.9 (`19.10 km/s`) | **`+818.3`** (`+48.1/bin`) | **IMBH strongly preferred** (data `19.98 km/s`) |
| HST PM `30–50"` (48 bins) | 22,349.8 (`19.09 km/s`) | 23,411.9 (`18.88 km/s`) | **`+1,062.1`** (`+22.1/bin`) | **IMBH strongly preferred** (data `19.54 km/s`) |
| HST PM `50–100"` (198 bins) | 84,410.2 (`18.38 km/s`) | 85,024.3 (`18.27 km/s`) | **`+614.0`** (`+3.1/bin`) | **IMBH preferred** (data `18.76 km/s`) |
| **Subtotal `R < 100"` (270 bins)** | **118,691.9** | **121,862.5** | **`+3,170.6`** | **12.3k IMBH wins by `−3,171`** |
| HST PM `100–200"` (535 bins) | 185,617.7 (`16.94 km/s`) | 183,230.7 (`16.89 km/s`) | **`−2,387.0`** | `M_BH=100` wins (data `16.89 km/s`) |
| HST PM `200–320"` (585 bins) | 176,539.7 (`15.18 km/s`) | 173,151.2 (`15.16 km/s`) | **`−3,388.5`** | `M_BH=100` wins (data `14.94 km/s`) |
| Gaia DR4 PM `400–2000"` (`set3/`) | 59,355.3 | 57,094.4 | **`−2,260.9`** | `M_BH=100` wins **100–600× outside $r_{\rm infl}$!** |
| MUSE (`set0/`) + LVM (`set2/`) + RVS (`set4/`) | 7,366.4 | 7,143.7 | **`−222.7`** | `M_BH=100` wins |
| **3D Intrinsic Mass (`intrinsic/`, `1%` err)** | **34,579.6** | **25,398.1** | **`−9,181.5`** | **`M_BH=100` wins massively!** |
| **Total `kinchi2` (table)** | **554,663.0** | **549,182.6** | **`−5,480.4`** | **Global `kinchi2` reverses the inner sign!** |

*(Note on `batch_d5494` live status as of 2026-12-15 11:08 UTC: all six orbit libraries `cf01..cf06` have finished integrating and were inspected directly below. Weight solves are complete for `cf01` [`kinchi2 = 549,182.6`, `mass_chi2 = 26,311.4`] and `cf05` [`M_BH = 12,287, msbh = 2.5`: `kinchi2 = 561,341.2`, `mass_chi2 = 35,096.5`]; `cf02, cf03, cf04, cf06` are queued behind sequential `ncpus_weights: 1` on `astro-node-13`.)*

### 1.2 Hypothesis Testing: Ruling Out Bugs & `orbstart`, Proving the Exact Two-Part Mechanism

I directly audited `beginbox.dat`, `orblibbox.log`, `orblib.log`, `orblibbox.dat_orbclass.out`, `orblibbox_qgrid.dat`, `orblib_qgrid.dat`, `orbit_weights.ecsv`, `mass_qgrid.ecsv`, and the full `N = 153` `dr4std/grid/NGC5139_output/all_models.ecsv`.

#### Ruled Out:
1. **NOT an `orbstart` energy-grid shift:** Comparing `beginbox.dat` across `cf01 (100)`, `cf02 (3.16k)`, `cf03 (5.5k)`, `007_001 (12.3k)`, and `cf04 (30k)` shows the starting shell radii agree to **`< 0.14%` outside `iE = 25` and `< 0.96%` max across all 90 undithered shells** (`start_grid.json` fingerprint identical: `bc6c5387...`).
2. **NOT an integrator failure / backup-orbit bug:** Parsing `orblibbox.log` across all 5 models confirms **`FAILED = 0`, `LARGER NMAX = 0`, `STEP SIZE TOO SMALL = 0`** in every single model. Every energy-accuracy retry succeeded cleanly.
3. **NOT a `config` or `sBH` artifact:** `cf05` (`msbh = 2.5`) and `cf06` (`msbh = 3.0`) at fixed `M_BH = 12,287` have **identical** `orblibbox.log` retry counts (`11,809` and `12,109` vs `12,035` in `007_001`) and `cf05` has virtually identical `mass_chi2 = 35,096.5` (vs `35,564.9` in `007_001`). The effect is driven **exclusively by the central point mass `M_BH`**.

#### Proven Mechanism A — Merritt & Fridman (1996) / Valluri & Merritt (1998) Chaotic Scattering of Centrophilic Box Orbits:

In a flattened triaxial potential (`q = 0.472, p = 0.961`), box orbits launched from rest on the equipotential surface (`L = 0`) plunge straight through the center every crossing time. Once $M_{\rm BH}/M_\star \gtrsim 10^{-3}$ (the classic Merritt & Quinlan 1998 / Valluri & Merritt 1998 chaos threshold), pericenter deflection destroys regular centrophilic box orbits far outside $r_{\rm infl}$ (`~4.5"` at `12.3k`). Here:
- `cf01` (`100 Msun`): $M_{\rm BH}/M_\star = 2.6 \times 10^{-5}$ (**sub-critical** — regular boxes survive).
- `cf02` (`3,162 Msun`): $M_{\rm BH}/M_\star = 8.3 \times 10^{-4}$ (**chaos onset**).
- `007_001` (`12,287 Msun`): $M_{\rm BH}/M_\star = 3.2 \times 10^{-3}$ (**super-critical**).
- `cf04` (`30,000 Msun`): $M_{\rm BH}/M_\star = 7.9 \times 10^{-3}$ (**deep chaotic regime**).

**Five independent quantitative proofs directly from the node files:**

1. **Direct detection of chaotic spin diffusion in `orblibbox.dat_orbclass.out` at the exact offending radii (`r = 80"–213"`):** Regular box orbits have zero time-averaged angular momentum (`|<L>|/(<r>v) ≈ 0`). Sticky/diffusing chaotic orbits integrated for 200 periods fail to cancel `<L>`, yielding `lam = |<L>|/(<r>v) > 0.05`. Across energy shells `iE = 18..21`:
   - `iE = 18` (`<r> = 81"`): `frac(lam > 0.05)` jumps **3.5×**: `0.080` (`100`) → `0.110` (`3k`) → **`0.284`** (`12.3k`) → `0.221` (`30k`).
   - `iE = 19` (`<r> = 111"`): jumps **4.8×**: `0.088` (`100`) → `0.100` (`3k`) → **`0.305`** (`12.3k`) → **`0.426`** (`30k`).
   - `iE = 20` (`<r> = 153"`): jumps **4.1×**: `0.094` (`100`) → `0.073` (`3k`) → **`0.188`** (`12.3k`) → **`0.389`** (`30k`).
   - `iE = 21` (`<r> = 213"`): jumps **2.2×**: `0.090` (`100`) → `0.070` (`3k`) → `0.093` (`12.3k`) → **`0.194`** (`30k`).
   *(Subtle trap caught in audit: DYNAMITE's `integrator_find_orbtype` in `orblib_f.f90:656-680` classifies any orbit whose $L_x, L_y, L_z$ all change sign as `otype = 4` ("BOX"), so it is **completely blind** to chaotic box orbits at `iE = 18..21` (`BOX(4) = 0.98–0.99` in all models!). Meanwhile, its `otype = 5` ("CHAOS") jumps from `1.7%` [`cf01`] to `12.1%` [`3k`] → `15.9%` [`12.3k`] → `18.7%` [`30k`] strictly in `iE = 0..6` [`r = 0.26"–1.9"`], where $\mathbf{L}$ is nearly conserved by the Keplerian IMBH — i.e., Keplerian rosettes inside $r_{\rm infl}$, not outer chaos.)*
2. **10× collapse of NNLS box-orbit weights in `iE = 19–21`:** Directly comparing `orbit_weights.ecsv` for `007_001` vs `cf01`:
   - `iE = 19` (`111"`): box weight collapses **4.3×** (`0.00052` in `cf01` → `0.00012` in `007_001`).
   - `iE = 20` (`153"`): box weight collapses **10.0×** (`0.00291` in `cf01` → `0.00029` in `007_001`).
   - `iE = 21` (`213"`): box weight collapses **2.0×** (`0.00759` in `cf01` → `0.00376` in `007_001`).
   - Total box fraction falls `6.32% → 5.12%`, and active orbit count falls `18,353 → 15,032` (`−18%`). Chaotic orbits are rounder and noisier than regular boxes, so NNLS abandons them and tries to compensate with tube orbits (`tube` jumps `+0.00855` in `iE = 20–21`).
3. **129× surge in pericenter accuracy retries (`orblibbox.log`):** `93` (`100`) → `6,102` (`3k`) → `8,091` (`5.5k`) → `12,035` (`12.3k`) → `14,957` (`30k`) — pure signature of close central BH deflections of plunging box orbits (`orblib.log` tube retries remain 12× smaller: `8 → 959 → 1,985`).
4. **+27% phase-space volume inflation:** Compressed `orblibbox_pm_hist.dat.bz2` balloons from `470.2 MB` (`cf01`) to `598.6 MB` (`007_001`) because chaotic box orbits spray across far more `(aperture, vx, vy)` bins.
5. **Monotonic `mass_chi2` penalty across the full `N = 153` production grid (`dr4std/grid/all_models.ecsv`):** In the `N = 108` basin (`kinchi2 < 575k`), median `mass_chi2` rises monotonically with `M_BH`:
   - `100 Msun` (`cf01`): `26,311` (`25,398` intrinsic)
   - `10k–15k Msun` (`n = 56`): `34,698`
   - `15k–25k Msun` (`n = 26`): `38,177`
   - `25k–50k Msun` (`n = 19`): `43,537`
   - `50k–110k Msun` (`n = 2`): `58,167`  
   In the deep basin (`kinchi2 < 565k, n = 78`), `r(log10(m-bh), mass_chi2) = +0.333`, and across the basin `r(mass_chi2, kinchi2) = +0.285`. (Furthermore, `mass_chi2` ALSO jumps sharply at `p > 0.985` [`46,601` vs `33,321` at `p = 0.970–0.985`, `r(p, mass_chi2) = +0.386`], reflecting triaxial start-space degeneracy near axisymmetry.)

#### Proven Mechanism B — Catastrophic Coupling via the Un-floored 1% (`lum_intr_rel_err = 0.01`) 3D Intrinsic Mass Grid:

Note first a critical parameter check from `config_turbo_v3.yaml:190`: **`lum_intr_rel_err = 0.01` (1%, NOT 2%)**, applied to all `40 × 20 × 20 = 16,000` 3D octant cells **with zero absolute floor**! Decomposing `Δ(intrinsic_mass chi2) = −9,181.5` (`34,579.6 → 25,398.1`) across the 40 radial shells (`mass_qgrid.ecsv` + `orblib*_qgrid.dat.bz2`) reveals **two massive peaks**:

1. **Inner Peak (`r = 0.78"–9.16"`, shells `ir = 4..14`):** accounts for **`−3,956` (43% of the entire `intrinsic_mass` $\chi^2$ gap!)** despite enclosing only **`0.005%` (`5 × 10^-5`) of the cluster's light!** In every shell, the total radial shell mass matches to `< 0.01%` (`rel_err = −0.0001`), proving this `−3,956` penalty is **100% 3D angular `(theta, phi)` sampling noise** from Keplerian/perturbed orbits passing through `r < 10"`, massively amplified because a `1%` relative error gives a `10^-9`-mass inner cell the same weight as a `10^-3`-mass half-light cell!
2. **Box-Chaos Peak (`r = 35"–265"`, `ir = 21..29`, plus `520"–816"`, `ir = 33..34`):** accounts for **`−3,592` (39% of the gap)** — located precisely where chaotic box orbits fail to maintain the flattened triaxial `(theta, phi)` figure!

Because NNLS minimizes `chi2_total = chi2_kin + chi2_intrinsic_mass + chi2_proj_mass`, the `+9,182` intrinsic-mass burden in `007_001` forces the solver to **sacrifice outer kinematic $\chi^2$ (`−5,775` in HST `100–320"`, `−2,261` in Gaia PM `400–2000"`)** to patch angular mass residuals in chaotic and ultra-low-mass inner cells. (This independently corroborates the local `tier3b_eim_summary.json` finding that merely adding `floor_rel = 1e-4` to `eim` drops `kinchi2` by `−13,766` and cuts seed jitter `3.92×`!)

### 1.3 Scientific Consequence for Paper 1

**A skeptical ApJ referee WILL REJECT any claim that "bulk kinematics alone do not detect or disfavor an IMBH" derived from global triaxial `kinchi2`.**
- Inside `R < 100"` — the *only* region where a `12k–30k Msun` IMBH has direct gravitational leverage — the `12.3k` IMBH **genuinely improves HST PM by `Δchi2 = −3,171` (`−97/bin` inside `15"`)**, pulling the central dispersion up toward the observed `20.43 km/s`!
- Global triaxial `kinchi2` flips that `+3,171` central preference into a `−5,480` penalty purely via **non-local chaotic box-orbit scattering at `100–600 × r_infl`** amplified by an **un-floored 1% 3D mass grid**.
- **Physical silver lining (Merritt & Quinlan 1998):** This finding is actually an *interesting* astrophysical diagnostic in its own right — at $r \approx 150''$ (`4 pc`), $\omega$ Cen's dynamical time is only `~0.23 Myr` (`~50,000` crossing times in 12 Gyr). A real `1.7–3 × 10^4 Msun` IMBH ($M_{\rm BH}/M_\star \approx 0.5\text{–}0.8\%$) **cannot coexist with a strongly triaxial inner core** (`p = 0.96, q = 0.47`); it rapidly axisymmetrizes the core via chaotic scattering! Thus, testing **axisymmetric / near-oblate** potentials (`p -> 1` in axisymmetric mode, without triaxial box-orbit pathologies) AND evaluating **localized central kinematic likelihood (`R < 30"–100"`)** with a **floored `eim` (`floor_rel = 1e-4`, `lum_intr_rel_err = 0.02`)** is mandatory before making *any* bulk-kinematic IMBH claim.

---

## Verdict 2: Escape Velocity (`74.4` vs `62.0 km/s`), the Unphysical sBH Spike, & Goold+26 Fast-Star Constraints

### 2.1 Audit of the 4-Part Escape-Velocity Gap & The Unphysical sBH Subcluster

The `LOCAL_AUDIT_REPORT.md` 4-part decomposition of `74.44` vs `62.0 km/s` is mathematically verified:
- Sphericalized DR4 stars ($\Phi(\infty) = 0$, $M_\star = 3.813 \times 10^6 M_\odot$): **`62.55 km/s`**
- + Oblate/triaxial deprojection (`q = 0.472`): **`+3.29 km/s`** → `65.84 km/s`
- + Milky Way tidal truncation at $r_t = 2800''$ (`74.6 pc`, $\psi(r_t) = 219.6\ (\text{km/s})^2$, $\sqrt{2\Phi(r_t)} = 20.96\text{ km/s}$): **`−3.43 km/s`** → **`62.41 km/s`** (matching Baumgardt & Hilker 2018 / Goold+26's `62.0 km/s` to `0.4 km/s`! Scaling $M_\star$ to Baumgardt's `3.55e6 Msun` gives `60.23 km/s`, explaining the `+2.2 km/s` DR4 $M_\star$ piece).
- + `007_001` sBH subcluster (`fM = 1.961, fr = 0.721`, $M_{\rm sBH} = 91{,}745\ M_\odot$): **`+8.60 km/s`** → **`74.44 km/s`** (`71.35 km/s` tidal-truncated) — **69% of the entire `+12.4 km/s` gap!**

**CRITICAL NEW ASTROPHYSICAL RED FLAG (Direct MGE Calculation):** Computing the 3D central density and enclosed mass profile directly from `mge_mass_model.json` exposes a fatal physical pathology in the production grid's best models:
- $\omega$ Cen's central 3D stellar density (`ml = 2.915`) is $\rho_{0,\star} = \mathbf{3{,}314\ M_\odot\text{ pc}^{-3}}$, with $r_{h,\star} = 11.58\text{ pc}$ (`435"`). Inside a 3D sphere of `r < 15"` (`0.40 pc`), there are only **$784\ M_\odot$ of stars** (and only $32\ M_\odot$ inside `r < 5"`).
- In `007_001` (`msbh = 1.96, rsbh = 0.72`), the sBH subcluster reaches $\rho_{0,\rm sBH} = \mathbf{1.14 \times 10^6\ M_\odot\text{ pc}^{-3}}$ (**344× denser than the stars!**), putting **$12{,}143\ M_\odot$ of sBHs inside `r < 15"`** (15.5× the stellar mass!) and **$4{,}210\ M_\odot$ inside `r < 5"`** (131× the stellar mass!).
- In the `#1` best model of the live `N = 153` grid (`012_002`, `msbh = 1.97, rsbh = 0.55`), $\rho_{0,\rm sBH} = \mathbf{2.58 \times 10^6\ M_\odot\text{ pc}^{-3}}$ (**778× denser than the stars!**) — and **8 of the top 10 models** slam `mscale-sbh` against the upper bound `1.8–2.0` and `rscale-sbh` against the lower bound `0.55–0.72`!

**Why a referee (Baumgardt / Kremer / Merritt) will immediately reject this:**
1. **The optimizer is abusing `sBH` as a surrogate for a radial $M/L(r)$ gradient:** Because constant `ml = 2.915` underpredicts HST PM inside `R < 50"` while overshooting `R > 200"`, the only way to add central mass without raising outer dispersion is to crush `sBH` into the prior corner (`fM -> 2.0, fr -> 0.55`).
2. **Dynamical impossibility of coexisting IMBH + hyper-dense sBH subcluster:** In N-body / CMC models of $\omega$ Cen (Baumgardt et al. 2019; Zocchi et al. 2019; Kremer et al. 2020; Weatherford et al. 2020), a retained sBH subcluster *without* an IMBH self-heats via 3-body BH binaries and stays puffed up at $r_h \sim 2.5\text{–}4\text{ pc}$ ($\rho_0 \lesssim 10^4\text{–}10^5\ M_\odot\text{ pc}^{-3}$). Conversely, if a **`15k–30k Msun` IMBH** is present (as required by the fast stars), dynamical friction and IMBH–sBH hardening rapidly **eject** most stellar-mass BHs on a Gyr timescale (Leigh et al. 2014; MacLeod et al. 2016; Askar et al. 2021). Simultaneously putting a `20k` IMBH AND a `2.6 × 10^6 Msun/pc^3` sBH spike at the center double-counts central dark mass and artificially binds 8 of the 12 fast stars!

### 2.2 Physically Defensible $v_{\rm esc}$ and $P_{\rm bound}$ Formulation for Paper 1

The current saved runs stack **three downward biases** on $M_{\rm BH}$ (no tidal truncation `−6–8%`, 2D `z = 0` `−34–40%`, hard `2σ` cliff `−20%`) on top of an unphysical `+8.6 km/s` sBH inflation and a `5.43` vs `5.494 kpc` distance mismatch (`−2 to −3.6%`). The minimal, referee-proof baseline for Paper 1 is:

1. **Escape velocity definition — Milky Way tidal truncation MUST be the baseline:**
   $$v_{\rm esc}(r) = \sqrt{2\bigl[\psi_{\rm tot}(r) - \psi_{\rm tot}(r_t)\bigr]}, \qquad r_t \approx 2800''\ (74.6\text{ pc}).$$
   - **Why:** $\omega$ Cen orbits deep inside the Milky Way ($R_{\rm GC} \approx 6.4\text{ kpc}$, $R_{\rm peri} \approx 1.3\text{ kpc}$) with observed tidal tails (Ibata et al. 2019). Any star reaching $r_t$ is irreversibly stripped; requiring escape to $r = \infty$ in an empty universe is unphysical (and in fact $r_t = 2800''$ is still conservative relative to the pericentric Jacobi radius `~40–50 pc`). Show $\Phi(\infty) = 0$ only as a bracketed sensitivity bound.
   - **Self-consistent dark-remnant treatment:** Once a smooth radial $M/L(r)$ (WDs + NSs + mass segregation) is included, enforce a physically motivated **IMBH vs sBH exclusion or prior** (i.e., either (a) `IMBH + smooth M/L(r)` with `sBH` subcluster capped at realistic post-IMBH retention `<= 10^4 Msun`, vs (b) `sBH-only` model with `M_BH = 0` as the explicit competing hypothesis — which fails the fast stars A, C, D, K!).
2. **Likelihood — Untempered soft Bayesian $\log P_{\rm bound}$ (`T_esc = 1`) MUST replace `escape_mode="hard"`:**
   - The `2σ` binary step (`P >= 0.02275` at zero penalty) has no statistical justification and drops the median $M_{\rm BH}$ by `20%` (`19.1k` vs `23.9k`, and `25.9k` with tidal truncation). Because the fast-star velocities are independent measurements of distinct individual stars (not correlated 529-bin histograms), their exact likelihood $\sum_i \ln P_{{\rm bound},i}$ MUST enter untempered (`T_esc = 1`) — while keeping kinematic tempering separate and explicitly calibrated.
3. **2D (`z = 0`) vs 3D LOS-marginalized ($r = \sqrt{R^2 + z^2}$) — Report BOTH clearly:**
   - **Strict/deterministic floor (`z = 0`, soft velocity marginalization):** Model-independent absolute lower limit directly comparable to Goold+26 Eq. (5) (`1.66 × 10^4 Msun` at NW, `3.47 × 10^4 Msun` at AvdM10).
   - **Probabilistic 3D posterior (LOS-marginalized over $z$):** Physically realistic (10 stars cannot all lie at $z = 0$!), raises the lower limit by `+34–40%`. **Crucial refinement:** test sensitivity to the $P(z)$ prior (isotropic Gaussian $\sigma_z = 0.95''$ vs Bahcall–Wolf cusp $\rho \propto r^{-1.5\text{ to }-1.75}$ vs `0.5×–1.5× σ_z`), because `escape.py:279` rightly notes a 10-star $\sigma_z$ carries `~30%` sampling uncertainty.
4. **Fast-star sample robustness (Single-Epoch Binary Caveat in Goold+26 Sec 4.3!):**
   - Goold+26 explicitly warn that newly added NIRSpec stars `H–L` rely on **single-epoch RVs** susceptible to tight-binary orbital velocity kicks — and **Star K (`v_LOS = +86.9 ± 10.0 km/s`) co-drives the NW minimum mass alongside Star A (`16.6k` vs `16.5k`)!** Paper 1 MUST quote posteriors for three nested samples: (i) **all 12 stars** (`A–E, H–L` 3D + `F, G` 2D), (ii) **Goold+26 `3σ` core sample (`A–D, K`)**, and (iii) **multi-epoch PM-only binary-immune baseline (`A–G`, Häberle+24)** (plus checking `NW` vs `AvdM10` IMBH center).
5. **Distance consistency (`5.494` vs `5.43 kpc`):**
   - Rescale `v2d` and `v2d_err` in `fast_stars_goold26.ecsv` by `5.494 / 5.43` (`+1.18%`) whenever coupling to the `D = 5.494 kpc` DYNAMITE models (a `~2–4%` effect on $M_{\rm BH,min}$, matching Goold+26 Sec 4.4.3's $M \propto D^3$ scaling). Mixing `5.43 kpc` fast-star speeds with a `5.494 kpc` potential is an avoidable internal inconsistency.

---

## Verdict 3: Outer Gaia DR4 Anisotropy (`sigR` Virial Wall), `R = 200–550"` Overshoot, & Kamann Logistic $M/L(r)$

### 3.1 Physical Decomposition of the Four Candidate Causes

Directly comparing `gaia_aniso_results.json` (`007_001_baseline`, `007_001_gaia_only`, `007_001_wgaia_10/50`) and `audit_iter6/part2_deep_audit.json` isolates **three distinct, real physical mechanisms** (and rules out distance `D` as the primary cause):

| Candidate Mechanism | Verdict | Quantitative Astrophysical Basis |
|---|---|---|
| **(a) Radial $M/L(r)$ gradient (remnants + mass segregation)** | **PRIMARY CAUSE #1** (`~50–60%` of outer wall) | Constant `ml = 2.915` (pinned by HST PM inside `300"`) yields $M_\star = 3.813 \times 10^6 M_\odot$ (`+7.4%` above Baumgardt+18 `3.55e6`), giving `~15–25%` excess enclosed mass at `R = 350–2100"`. **Crucial proof:** even in `007_001_gaia_only` (HST weight = 0!), model `sigR` hits an unbreakable virial wall `+10–15%` above Gaia data across every single ring (`12.87 vs 11.61`, `10.16 vs 8.99`, `7.95 vs 7.28`, `6.67 vs 5.81 km/s`). Only lowering outer $M/L(r)$ can lower this virial floor. |
| **(b) Differential population kinematics (partial energy equipartition: HST faint MS vs Gaia/MUSE/LVM/RVS RGB!)** | **PRIMARY CAUSE #2 — CRITICAL & CURRENTLY MISSING!** (`~30–40%` of `150–350"` overshoot) | At the **exact same radii (`R = 150–320"`)**, `007_001` matches HST PM (`med_sigR = 16.56 vs 16.17`, `med_sigT = 14.63 vs 14.51`, `+1.6%`) while simultaneously overshooting **MUSE by `+7.4–9.5%`**, **LVM by `+6.7%`**, **Gaia PM by `+12.6%`**, and **Gaia RVS by `+8.1%`**! **NO radial $M/L(r)$ profile can separate two tracers at the same radius!** HST PM `veldist` counts are dominated by faint main-sequence stars (`m ~ 0.50–0.60 Msun`), whereas MUSE, LVM, Gaia PM, and RVS sample RGB/SGB giants (`m ~ 0.80 Msun`). With $\omega$ Cen's measured partial equipartition $\sigma \propto m^{-\eta}$, $\eta \approx 0.10\text{–}0.15$ (Watkins et al. 2022; Häberle et al. 2025), $\sigma_{\rm HST}/\sigma_{\rm RGB} = (0.55/0.80)^{-\eta} = \mathbf{+3.8\%\text{ to }+5.8\%}$ (up to `+7.8%` at $\eta = 0.20$)! Treating HST MS and Gaia/MUSE RGB as a **single stellar population** forces a single constant-$M/L$ model to split the difference (or let HST's `88.1%` weight dictate a `~10%` too-high $M/L$ for the giants!). |
| **(c) Milky Way tidal stripping / non-equilibrium outskirts (`R > 1000"`)** | **REAL SECONDARY CAUSE** (drives outer `sigT/sigR > 1.05–1.16`) | Gaia DR4 exhibits a clean transition from radial anisotropy at `350–700"` (`sigT/sigR = 0.88`) to **tangential anisotropy** at `1100–1500"` (`1.053`) and `1500–2100"` (`1.119`, and `~1.13–1.16` after fixing the `+14.3°` PA bug in `gaia_anisotropy_feasibility.py`). In tidally limited clusters (Baumgardt & Makino 2003; Tiongco et al. 2016; Vasiliev & Baumgardt 2021), preferential stripping of radial-orbit stars ($r_{\rm apo} > r_J$) creates a tangentially biased halo beyond `~0.4–0.5 r_t` (`~1100–1400"`). DYNAMITE's isolated potential (`rmax = 5000"`, no Galactic tide) retains radial orbits with $r_{\rm apo} > 2800''$ that cannot survive in reality, elevating outer `sigR` and suppressing `sigT/sigR`. |
| **(d) Distance `D` (`5.494` vs `5.25–5.43 kpc`)** | **MINOR / CANNOT SOLVE GAIA WALL** | Lowering `D` from `5.494` to `5.25 kpc` (`−4.4%`) scales **both** HST PM and Gaia PM identically (`−4.4%`), so it can partially ease the HST-vs-MUSE/LVM/RVS (`PM vs LOS`) tension by `~4%`, **but cannot touch the `+12.6%` HST-vs-Gaia PM offset or the `sigR` virial wall**, and violates the `5.43–5.494 ± 0.06 kpc` kinematic distance at `~4σ`. |

**Critical diagnostic sanity check for Paper 1:** Before trusting any radial $M/L(r)$ amplitude, check whether restricting HST PM to **RGB/TO stars matching the Gaia/MUSE mass range (`~0.75–0.85 Msun`)** removes the `R = 150–320"` HST-vs-MUSE/Gaia jump! If it does, fitting faint MS + RGB stars simultaneously with a single DF is a **classic mass-segregation/equipartition bias** that every globular-cluster referee (Kamann, Baumgardt, Watkins, Bellini) will spot immediately!

### 3.2 Scrutiny of Kamann Logistic $M/L(r)$ & the G09 Flattening Caveat

1. **Bug confirmation in `kamann_logistic_ml.py`:** Confirmed directly by reading `kamann_logistic_ml.py:109, 134`: wait — note a positive update in the current file! Lines `109` and `135` in `/Users/pesmith/research/veldist/experiments/fitstat/kamann_ml/kamann_logistic_ml.py` **NOW pass `L_weights=L` and `L_weights=L_i`** (the bug flagged in `LOCAL_AUDIT_REPORT.md` has already been fixed locally, matching the `10:58` sync timestamp on `astro-node-11`!). Good!
2. **Assessment of the G09 oblate flattening caveat (`11–13%` pole-to-equator $M/L$ anisotropy):**
   - Inspecting `mge_mass_model.json` directly: G09 (`sig = 192.1"`, `13.5%` of total light) has `q_obs = 0.7660`, surrounded by much rounder G08 (`sig = 92.5"`, `q_obs = 0.9494`) and G10 (`sig = 267.4"`, `q_obs = 0.8805`). At `q_stars = 0.472`, G09 deprojects to `q_intr = 0.472` while G08/G10 remain `0.90/0.76`.
   - Scaling `stars.mge_pot` Gaussian-by-Gaussian multiplies G09 by `w_09 ~ 1.42–1.50` while leaving G10 near `1.05–1.10`, creating a **spurious `11–13%` equator-to-pole $M/L$ excess** (an unphysical dark equatorial belt at `r = 200–350"` — whereas real relaxed dark remnants WDs/NSs/sBHs are *rounder* than the luminous rotating stars!).
   - **Verdict:** **Not fatal for a quick exploratory test, but UNCLEAN for Paper 1** — and it is **trivially eliminated** in either of two cleaner ways:
     - **Recommended Option A (Cleanest Physics — Separate Spherical / Round Dark-Remnant MGE):** Write $\rho_{\rm pot}(\mathbf{x}) = \Upsilon_{\rm out}\,\rho_{\rm lum}(\mathbf{x}) + \rho_{\rm dark}(r)$, where the radially concentrated dark-remnant / mass-segregation excess $\rho_{\rm dark}(r) = \Upsilon_{\rm out}[\Upsilon_{\rm ratio}(r)-1]\bar{\rho}_{\rm lum}(r)$ is represented as a **separate spherical (or constant-$\bar{q}=0.90$) MGE dark component** (`StellarBlackHolesMGE`-style, already supported natively in `parameters_pot.in` with zero Fortran changes!). This gives **0% artificial pole-to-equator $M/L$ anisotropy**, keeps `stars.mge_pot = stars.mge_lum`, leaves `(q, p, u)` unchanged, and cleanly separates the luminous SSP mass-to-light ratio $\Upsilon_{\rm out}$ from the dark-remnant profile.
     - **Option B (If keeping `mge_pot` scaling):** Refit the photometric MGE with a physical flattening floor **`q_obs >= 0.83`** (matching $\omega$ Cen's true peak isophotal axis ratio $1 - \epsilon_{\max} \approx 0.83$; G09's `0.766` is an MGE regularization oscillation absorbed by round G08/G10). That cuts the pole-to-equator $M/L$ artifact from `11–13%` to `< 3%` while simultaneously improving the physical fidelity of the deprojected stellar potential.

---

## Summary Referee Matrix for Paper 1

### A. What Is Genuinely Strong Science (Keep & Highlight)
1. **Unprecedented 5-dataset 3D kinematic compilation + verified coordinate frame:** HST PM (`1,406` 2D histograms) + Gaia DR4 PM (`69` 2D histograms out to `2100"`) + MUSE (`166` LOSVDs) + LVM (`107` mean velocities) + Gaia DR4 RVS (`18` LOSVDs), frame-verified (`x-East`, `PA_KIN = 104.3°`, `D = 5.494 kpc`).
2. **Gaia DR4 outer tangential anisotropy discovery:** Clean, statistically robust transition from radial anisotropy (`sigT/sigR = 0.88` at `350–700"`) to tangential anisotropy (`1.05` at `1100–1500"`, `1.12–1.16` at `1500–2100"`), verified directly between raw star-by-star fits and `veldist` 2D histograms.
3. **Exact physical reconciliation of $\omega$ Cen's escape velocity (`62.4 km/s` tidal-truncated deprojected stars vs Baumgardt/Goold+26 `62.0 km/s`)** and transparent decomposition of the `+12.4 km/s` discrepancy.
4. **Honest identification of the Merritt & Fridman (1996) chaotic box-orbit scattering bias in triaxial Schwarzschild IMBH modeling** — turned from a hidden landmine into a landmark methodological contribution if properly diagnosed and controlled!

### B. What a Tough ApJ Referee WILL Reject (Must Fix Before Submission)
1. **Claiming bulk kinematics disfavor/do not detect an IMBH from global triaxial `kinchi2`** while `R < 100"` favors `12.3k` by `Δchi2 = −3,171` and global `kinchi2` is poisoned by chaotic box scattering + un-floored 1% 3D mass-cell noise (`−9,182`).
2. **Publishing a joint IMBH + `92k Msun` (`1.1–2.6 × 10^6 Msun/pc^3`) sBH subcluster** — dynamically inconsistent (IMBH ejects sBHs), hits both prior walls (`fM = 2.0, fr = 0.55`), and artificially inflates $v_{\rm esc}(0)$ by `+8.6 km/s`.
3. **Publishing fast-star IMBH bounds built with $\Phi(\infty) = 0$, `escape_mode="hard"` (`2σ` cliff), `z = 0`-only, unrescaled `5.43 kpc` speeds, and no check on single-epoch NIRSpec binary sensitivity (Star K).**
4. **Ignoring partial energy equipartition between HST faint MS stars and Gaia/MUSE/LVM/RVS RGB stars** at `R = 150–320"` when interpreting the dispersion overshoot and radial $M/L(r)$ gradient.
5. **Using uniform `T = 2000` tempering across `798,117` heterogeneous bins** (which reduces MUSE + LVM + RVS to `1.33%` of $\chi^2_{\rm kin}$ — effectively erasing all three LOS datasets!) alongside an un-priored homoscedastic GP in `log1p` space whose basin LOO error is `+7,200` (`z = +3.26` at `007_001`).

### C. Minimal Principled Physics Design for Paper 1

To produce an airtight, ApJ-bulletproof Paper 1 without boiling the ocean:

1. **Fix the Mass Model (2 clean physical hypotheses, no prior-wall sBH spike):**
   - Replace the constant-$M/L$ + hyper-dense sBH model with a **smooth radial $M/L(r)$ model** implemented via a **separate sphericalized/round dark-remnant MGE** (Option A above, or refitted photometric MGE with `q_obs >= 0.83`), capturing WDs + NSs + mass segregation with `Upsilon_out` free and `Upsilon_in / Upsilon_out` + `r_ml` free.
   - Explicitly contrast **two physically distinct central dark-mass models**:
     - **Model Family I (IMBH + Remnant $M/L(r)$):** Central point mass $M_{\rm BH} \in [0, 10^5]\ M_\odot$ + smooth remnant $M/L(r)$ (no `10^6 Msun/pc^3` sBH spike, or sBH capped at physical post-IMBH retention).
     - **Model Family II (No-IMBH + Realistic sBH Subcluster + $M/L(r)$):** $M_{\rm BH} = 0$ + realistic CMC/N-body sBH subcluster (`r_h >= 2.0 pc`, $\rho_0 \lesssim 10^5\ M_\odot\text{ pc}^{-3}$) — demonstrating quantitatively whether bulk kinematics can distinguish them and showing that Family II fails the fast stars.
2. **Fix the Schwarzschild Solver & Control the Triaxial Chaos Bias:**
   - Enable the **`eim` floor (`floor_rel = 1e-4`)** and **`lum_intr_rel_err = 0.02`** (eliminating the `−3,956` penalty from `0.005%`-mass inner cells and cutting MC jitter `3.9×`).
   - Run an **axisymmetric / near-oblate control track** (where regular loop orbits replace chaotic centrophilic boxes!) alongside the triaxial grid, AND inspect **radial kinematic $\chi^2$ (`R < 30"`, `R < 100"`, `R > 100"`)** separately so non-local triaxial chaos can never masquerade as a central IMBH exclusion.
   - Fix the `+14.3°` PA rotation bug and interlaced-tube slicing bug (`::2` vs `1::2`) in all anisotropy/orbit diagnostic plots.
3. **Address Tracer Equipartition & Tidal Outskirts Honestly:**
   - Perform a targeted **magnitude/mass-matched HST PM control (`RGB/TO only`, matching Gaia/MUSE)** (or explicitly measure and model the `~4–6%` HST-MS vs RGB dispersion ratio across `R = 150–320"`!) so partial equipartition is not misattributed to `M/L(r)` or `D`.
   - Cap or flag the equilibrium interpretation beyond `R > 1200"–1500"` (`~0.5 r_t`), explicitly discussing Milky Way tidal stripping of radial orbits as the physical origin of Gaia's outer tangential bias (`sigT/sigR = 1.05–1.16`).
4. **Principled Joint Bulk-Kinematics + Goold+26 Fast-Star Inference:**
   - Rescale `fast_stars_goold26.ecsv` `v2d` by `5.494 / 5.43`.
   - Adopt **Milky Way tidal-truncated $v_{\rm esc}$ ($r_t = 2800''$)** + **untempered soft Bayesian $\sum \ln P_{\rm bound}$ (`T_esc = 1`)** as the baseline.
   - Present a crisp sensitivity table crossing: `{2D z=0 floor vs 3D LOS-marginalized (Gaussian & cusp priors)}` × `{All 12 stars vs 3σ gold (A–D, K) vs PM-only binary-immune (A–G)}` × `{NW vs AvdM10 center}` × `{tidal r_t = 2800" vs Φ(∞) = 0}`.
   - Replace uniform `T = 2000` with **per-dataset effective-DOF / correlation-factor weighting** (so MUSE, LVM, and RVS are not erased to `1.3%`) and fix the GP surrogate (explicit noise/lengthscale priors + heteroscedastic variance in warped space, verified by zero basin LOO bias!).
