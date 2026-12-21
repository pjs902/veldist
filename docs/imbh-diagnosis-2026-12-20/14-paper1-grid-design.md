# 14 — Paper 1 Grid v5 design: veldist histograms -> DYNAMITE chi2 -> GP grid, per dark family (2026-12-21)

Built, smoke-tested and loaded in DYNAMITE; nothing launched, nothing committed. Code: `experiments/fitstat/paper1_grid_v5/`
(= `$W/dr4std/imbh_diag/paper1_grid_v5/` on the node, where the configs and input dirs live). Inputs: docs 01-13,
`imbh_diag/*/results`. VERIFIED = run or read here; INFERRED = reasoning.

## 1. What the design has to fix (from docs 04-13)

- Grid v3's +100-170 IMBH penalty is template coupling (one CMC shape: removing inner dark mass removes outer mass, doc 05)
  plus triaxial geometry: point-vs-extended is +70.9 triaxial, -3.1 axisymmetric with all shells ~0 (Test X), and the
  regulariser has no effect (Test L, lambda off..50: 67.5-70.9).
- The bulk cannot separate a 4.5e4 point mass from a compact dark cluster (doc 08: Delta chi2 1.5-4 with free dark mass and
  free beta) but gives an upper limit (<~6e4). The mass measurement comes from the fast stars (doc 10; HB26 review doc 13).
- Therefore: one grid per dark family, the fast-star term inside every model's own potential, per-shell chi2 stored,
  and the systematic spread from a robustness matrix rather than a tuned weight.

## 2. Parameters and priors (7-D per family; uniform in the listed variable)

| parameter | range | note |
|---|---|---|
| log10 M_BH | [2, 5] | Plummer a = 0.01" (Grid v3) |
| q | [0.20, 0.75] | Grid v3 |
| p | [0.90, 0.9995] | free (user); hi edge raised from 0.999 |
| u | [0.95, 0.99995] | DYNAMITE needs q <= p, max(q/q'_obs, p) < u <= min(p/q'_obs, 1), and snaps u to p when np.isclose(u, p); `ParAdapterV5` enforces u >= p + 2e-5 |
| ml | [2.1, 3.4] | constant M/L (Grid v3) |
| A `cmc`: log10 mscale, log10 rscale | [-0.3, 1.0], [-0.3, 0.5] | `mge_sbh_cmc5e3.ecsv`, 4.68e4 x mscale (Grid v3) |
| B `plummer`: log10 mscale, log10 rscale | [-0.3, 0.9], [-0.3, 0.3] | `mge_plummer_a92_unit1e5.ecsv`: M = 1e5 x mscale = 0.5-7.9e5; a = 92" x rscale = 46-184" (doc 09 prior 60-130" inside) |
| C `pfcusp` (optional): log10 mscale, log10 rscale | [0.0, 0.9], [-0.2, 0.2] | `mge_pf_sbh_mbh20000_v5_unit1e5.ecsv` (ref 3.87e5 -> mscale 3.9) |

**Family C fix (VERIFIED).** The old `mge_pf_sbh_mbh20000_unit1e5.ecsv` misses the cusp inside ~3": M(<r) is -97% at 0.3",
-77% at 1", -43% at 2", -9% at 3.1", <=4% beyond (knots started at sigma = 2", fit from 1"). `make_pf_mge_v5.py` refits with
knots 0.05-1500" over 0.1-2000": <=0.5% at 0.3-300", max 2.3% above 0.2", 6% only at the 0.1" edge (26 Gaussians). Inside 2"
the old file has 79 Msun per 1e5 unit against 139 (~230 Msun missing at mscale 3.9): dynamically minor, but it sits where
the fast stars are. C is still the M_bh = 20k-heated shape used at every M_BH (inconsistent at low M_BH): keep it optional.

**Near-axisymmetric corner.** At u - p ~ 1e-4..3e-3, ~1 deg in psi moves kinchi2 by 115-152 (doc 04 twins). The Grid v3 GP
features (theta, psi offset, linear M_BH) and ridge-aware candidate pool are reused unchanged; the axisymmetric limit is
covered by its own grid (robustness row G), not by hoping the triaxial GP resolves it.

## 3. Design and refinement (per family; `v5_driver.py`, Grid v3 machinery imported read-only)

| wave | models | selection |
|---|---|---|
| 1 | 120 | scrambled Sobol (seed 2026), feasible (q, p, u) |
| 2 | 60 | Grid v3 bulk GP p_GP x sigma_GP, Kriging-Believer batches of 12, T >= 60 |
| 3 | 96 | JOINT p x sigma with log p = -0.5 dchi2_GP / T(>=20) - 0.5 d(-2 ln L_fast) (fast-star table, base variant) |
| verify | 12 | 6 blind GP draws (pre-registered predictions) + 6 ml replicas (sigma_mc check) |

288 models per triaxial family; axisymmetric rows: `--n1 60 --n2 0 --n3 36 --n-verify 0` (96, 5-D). Wave 3 is what Grid v3
lacked: its bulk-only infill put most models at M_BH < 1e3, where the fast stars exclude everything (Delta > 1000, doc 10).

## 4. Per-model outputs

- DYNAMITE: all_models.ecsv (kinchi2, chi2), orbit_weights.ecsv; qgrid_light_only (no intrinsic moments).
- `score_v5.py` -> `out_*/v5_per_model.json`: kinchi2 per dataset x shell (<10, 10-30, 30-100, 100-300, >300"), chi2_prj,
  exact per-star -2 ln L (shape/ext), clip counts, and the fast-star -2 ln L (joint_sel, bound_sel) for variants base / mge /
  flat at the model's own (q, p). Uses the Grid v3 audit contractor, which asserts kinchi2 reproduction to < 0.05.
  VERIFIED on Grid v3 model orblib_000_000 (in a smoke copy): recon 12011.342 = table 12011.342.
- Intrinsic moments: after the grid, re-integrate <= 12 models per family (posterior median, M_BH ladder) with
  qgrid_light_only false (not built; a one-key config change).

## 5. Inference recipe (`run_v5_pocomc.py`; one run = one matrix cell)

ln L(theta | family) = -0.5 [B_GP(theta) - B_min] / kappa - 0.5 F(theta), kappa = 0.69, GP noise sigma_mc = 2.08 (doc 04).
B = kinchi2 (raw) | sum_s chi2_s / tau_s (tempered, doc 12 tau) | sum over kept shells (outer exclusion). F = fast-star
-2 ln L - min from `fast_star_table_<family>.npz` (31 log M_BH x 6 ml x 7 x 7 dark nodes at q = 0.42, p = 0.99; doc 10
recommended configuration = base; q, p enter at 0.03%). Reported per family: M_BH median, 68/95%; bulk-only 95% upper limit
(`--fast off`); fast-only (`--bulk off`); systematic spread = the range of medians/limits over the matrix rows below.
Smoke (VERIFIED, not science: Grid v3's 372 CMC rows, 3-node smoke fast table, tiny pocoMC): runs end to end in 117 s and gives
M_BH 7.7e3 [6.7e3, 9.1e3], i.e. raw bulk drags the joint below the fast-star 99% floor (1.2e4, doc 10). That tension is
the main open decision (section 8).

## 6. Robustness matrix

| row | variants | how | cost |
|---|---|---|---|
| F dark family | A cmc, B plummer, (C pfcusp) | separate grids | 288 each |
| G geometry | triax (free p) vs axisym (p 0.9999, u 0.99995) | separate grids (`config_*_prod_axisym`) | 96 each |
| D data selection | prod vs quality (Test 3 pack); tail (core_tail pack) | quality: weights-only re-solve of top 40/family (resolve_t3 pattern, NOT built); tail: new apertures -> new libraries | ~1 core-h / re-solve |
| S bulk statistic | raw; tempered full / no_twin / no_geometry; outer exclusion (drop >300", drop >100") | post hoc, `--bulk`, `--drop-shells` | none |
| L lambda | 0.5 vs 0.05, 5 | re-solve top 40 | low priority: Test L found no effect |
| P fast-star term | base / mge tracer / flat centre / off | `--fast` | none |
| bright18 | listed in the brief | pack never assembled; conflicts with "no magnitude-cut samples" | not planned |

## 7. Cost and staging (6.4-6.8 core-h/model, Grid v3 README; 1.46 GB/model measured: 543 GB / 372)

| stage | what | core-h | wall |
|---|---|---|---|
| 0 | fast-star tables x 2-3 (measured 4.4 s per evaluation) | 33 each | ~45 min at 48 workers |
| 1 | A and B triax, 288 each, one node each at 152 cores | 3,800 | ~13-15 h |
| 2 | A and B axisym, 96 each | 1,270 | ~4-5 h |
| 3 | score_v5 (all models, 8 workers each), pocoMC matrix (~5-10 min per cell), quality/lambda re-solves | ~260 | ~3 h |
| opt | C pfcusp 288 (third node) | 1,900 | ~13-15 h |
| opt | tail iteration 2, 96 per family | 1,270 | ~4-5 h |

A + B + axisym ~ 5,100 core-h, ~18-20 h on astro-node-12 + 13; disk ~1.1 TB (405 TB free). Peak RAM ~150 GB per node
(5 NNLS workers x ~25 GiB, Grid v3). If the core_tail pack (doc 11) is signed off before launch, run stages 1-2 with
`--pack tail` (config verified: hst_pm 1399 + hst_core 23 apertures); else iteration 2. No M/L reuse anywhere.

Launch (main session; `run_v5.sh` sets PM_FLOAT32, QGRID_LIGHT_ONLY, OMP/MKL as run_grid_v3.sh; engine = dynamite-prod,
the Grid v3 engine; configs are generated, so regenerate with `make_configs.py` if the pack changes):
```
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; D=$W/dr4std/imbh_diag/paper1_grid_v5
printf '%s\n' "bash $D/run_v5.sh table cmc 48; bash $D/run_v5.sh table plummer 48" | ssh astro-node-13 "$W/launch.sh v5_tables"
printf '%s\n' "bash $D/run_v5.sh grid config_cmc_prod_triax.yaml && bash $D/run_v5.sh grid config_cmc_prod_axisym.yaml --n1 60 --n2 0 --n3 36 --n-verify 0" | ssh astro-node-13 "$W/launch.sh v5_cmc"
printf '%s\n' "bash $D/run_v5.sh grid config_plummer_prod_triax.yaml && bash $D/run_v5.sh grid config_plummer_prod_axisym.yaml --n1 60 --n2 0 --n3 36 --n-verify 0" | ssh astro-node-12 "$W/launch.sh v5_plummer"
printf '%s\n' "bash $D/run_v5.sh score config_cmc_prod_triax.yaml 8" | ssh astro-node-13 "$W/launch.sh v5_score_cmc"
printf '%s\n' "bash $D/run_v5.sh post config_cmc_prod_triax.yaml post_cmc_raw_base --bulk raw --fast base" | ssh astro-node-13 "$W/launch.sh v5_post"
```
The grid jobs need the tables first (wave 3 refuses without them; waves 1-2 take ~8 h, so the tables can also run in parallel).
Read: `out_<tag>/all_models.ecsv`, `out_<tag>/v5_per_model.json`, `post_*/summary.json` (params.m-bh: q16_50_84, q025_975).

## 8. Open decisions for the user

1. **Headline bulk statistic** (pre-register before looking): raw kinchi2/kappa (template-coupled veto stays; the smoke joint
   sits below the fast-star floor), tempered (doc 12), or outer-shell exclusion. The rest become matrix rows.
2. **Seed family A with Grid v3's 372 models?** Same pack, engine, settings and CMC template (only the p/u prior edges move);
   saves ~1,200 core-h. Needs a 6-model replica check (|Delta kinchi2| < 2 sigma_mc) before trusting it. Not built.
3. **Tail pack now or later:** the core_tail pack appeared at 03:14 (doc 11 not written yet). Launching on it avoids a second
   integration round.
4. **Family C:** run it (optional third node) or drop it (one shape for every M_BH).
5. **Plummer a range** 46-184" (built) vs doc 09's 60-130"; neither can mimic a 0.1-0.2 pc dark cluster.
6. **bright18 row:** drop (pack never built; conflicts with the no-magnitude-cut rule) or build.

## 9. Not checked

- No v5 model has run; wall times are Grid v3 scaled. The fast-star table, score and pocoMC paths were run only on
  smoke inputs. GP behaviour on B and C (different rscale meaning) is untested.
- score_v5 in smoke mode touched a Grid v3 model dir: `orblib_000_000/datfil` directory mtime changed (03:23:24); all files
  and their mtimes are unchanged (a temporary file created and removed by the orbit-library reader). Real runs only read v5 dirs.
- The quality/lambda re-solve script is not written; the tail-pack hst_core star meta in score_v5 is untested.
- sigma_mc on tempered B is taken as 2.08 (conservative); kappa is not re-derived for tempered B.
