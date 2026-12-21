# 06 — Tests L (regulariser) and X (axisymmetry): plan, built and smoke-tested (2026-12-21)

Context: Test 2 (`$W/dr4std/imbh_diag/decoupled_sbh/results.json`) found that replacing the inner dark mass by a 15k point
mass (fin0_mbh15000 − fin1_mbh100) costs Δkinchi2 = +70.9, located at HST 30–100" (+22.8) and 100–300" (+50.3), while HST < 10"
moves by +0.3 and M(>10") is unchanged. Two hypotheses: (A) the point mass changes the centrophilic (box) orbits of the triaxial
potential and with them the library available far out; (B) the regulariser (pearson_kl_mrad, λ = 0.5) reacts to the changed
library. Nothing below has been launched; the main session launches. Nothing existing was modified.

Models (both tests): fin1_mbh100 (extended reference), fin0_mbh15000, fin0_mbh30000, fin1_mbh15000.

## Test L — regulariser scan, re-solve only

- Code: `experiments/fitstat/imbh_diag/test_L/` = `$W/dr4std/imbh_diag/test_L/`: `resolve_L.py` (reuses Test 3's
  `resolve_t3.solve()/decompose()` with its module globals pointed at Test 2), `run_L.sh`, `compare_L.py`.
- λ ∈ {off, 0.05, 0.5, 5, 50}. DYNAMITE rejects `ridge_kl_lambda <= 0` with the mode on
  (`weight_solvers._ridge_kl_settings`), so λ = 0 is run as `ridge_mode` removed ("off"). Only the ridge keys differ from
  `decoupled_sbh/config_fin{0,1}.yaml` (verified by diff). Libraries are symlinked; each (λ, model) gets a fresh tree under
  `test_L/resolve/lam<L>/fin<tag>/`; results in `test_L/results/lam<L>__<model>.json`.
- Smoke (VERIFIED): `--dry` for {off, 50} × {fin1_mbh100, fin0_mbh15000} builds the trees and the NNLS object:
  ridge_kl = None (off) and {lambda: 50, floor: 1e-5}. NOT verified: a full solve with the ridge off (mf_wseqp has only been
  run with it on in this setup), and solve wall time on these Test 2 libraries.
- Control: the λ = 0.5 lane runs first in every process; `compare_L.py` checks |kinchi2 − Test 2| < σ_mc = 2.08 (doc 04 (c)).
  The re-solve is the same library + config, so it should agree to ~0.1 (Test 3's prod control reproduced Grid v3).
- Reader output: per (λ, model) kinchi2 and Δ vs fin1_mbh100 at the same λ, split into HST shells
  (<10, 10–30, 30–100, 100–300, >300"), Gaia, MUSE, RVS; `test_L/compare_L.json`.
  Reading: if Δ(fin0_mbh15000 − fin1_mbh100) and its 30–300" part collapse as λ → off, (B) holds; if Δ stays at ≈ +71 for all λ,
  the regulariser is cleared and the penalty is in the library (A or other).
- Cost: 4 processes × 16 MKL threads = 64 cores, ≤ 28 GB each (Test 3 `solved.json` peak RSS 22–28 GiB) → ≤ 120 GB;
  5 solves + 5 decompositions per process, ~30–60 min wall (INFERRED: Test 3 solves 144–248 s, decomposition ~75 s).

## Test X — near-axisymmetric geometry, new integration

- Code: `experiments/fitstat/imbh_diag/test_X/` = `$W/dr4std/imbh_diag/test_X/`: `make_x.py` (configs + geometry check, already
  run), `x_driver.py` (decoupled_driver.py with M_BH list and (p, u) from `rows.json`), `run_X.sh`, `read_x.py`
  (`read_decoupled.py` on the X configs, then side-by-side Δ with Test 2).
- Geometry: p = u = 0.9999 is rejected by DYNAMITE (it needs max(q/q'_obs, p) < u strictly and snaps u to p when
  `np.isclose(u, p)`). Used **p = 0.9999, u = 0.99995**: triaxiality T = 2.5e-4 vs 6.1e-2 in Test 2 (base p = 0.97537,
  u = 0.97538). Viewing angles (θ, ψ, φ) change from (48.01°, 90.10°, 1.15°) to (45.96°, 90.01°, 45.00°); φ is then
  irrelevant (the body is round in its equatorial plane). Intrinsic q = 0.44765 (flattest Gaussian) unchanged by construction;
  the other deprojected q_j change by ≤ 0.007 (e.g. 0.7452 → 0.7518), the 8 inner Gaussians stay round (q_j = 0.9998).
  Everything else as Test 2: same MGE files (`mge_sbh_fin{0,1}.ecsv`), q, ml = 2.4468, seed 4242, nE/nI2/nI3, dprkn8,
  PM_FLOAT32, intrinsic moments ON (qgrid_light_only false, DYNAMITE_QGRID_LIGHT_ONLY unset), no M/L reuse.
- Configs: `config_fin1` (M_BH 100, 15000), `config_fin0` (15000, 30000). Optional, cheap to configure: `config_fin1_t400`
  (100) and `config_fin0_t400` (15000) at the **Test 2 triaxial geometry** with orbital_periods 400 / sampling 100,000
  (CLAUDE.md control 2), testing whether the +71 is a phase-mixing artefact of the triaxial boxes.
- Smoke (VERIFIED): `x_driver.py --check` passes for all 4 configs (rows, angles, periods, seed, sBH file); orbitstart ICs
  for fin0_mbh15000 at the axisymmetric geometry ran in 24 s and wrote begin.dat/beginbox.dat of the Test 2 size;
  `read_x.py`'s comparison reproduces Test 2's +70.9 (+22.8, +50.3) when fed Test 2's own results. Projected masses are
  written to `test_X/out_fin*/`, nothing in `decoupled_sbh/` (input mtimes unchanged). Leftover smoke files: `test_X/smoke/`.
- Reading: compare Δ(point − extended) between X and Test 2. Absolute kinchi2 is not comparable across geometries (doc 04
  caveat: ~1° in ψ moves kinchi2 by ~100). If the axisymmetric Δ(fin0_mbh15000 − fin1_mbh100) drops to ≲ 10 with the 30–300"
  part gone, (A) holds. β(r) per model comes from the same reader.
- Cost: one process per config, 38 cores each (Test 2 setting). `axisym`: 2 × 38 = 76 cores, ~30–45 min; `all`: 4 × 38 = 152
  cores, T400 runs ~2× longer (~60–90 min). Memory: Test 2 ran 4 such processes with the whole node at ≤ 73 GB used, so plan
  ≤ 40 GB (axisym) / ≤ 80 GB (all). Disk ~10 GB per T200 model, ~20 GB per T400 model (≤ 80 GB). Reader ~15–30 min, 4 workers
  (not timed).

## Launch (main session)

```
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
printf '%s\n' "bash $W/dr4std/imbh_diag/test_L/run_L.sh" | ssh -o BatchMode=yes astro-node-1X "$W/launch.sh imbh_testL"
printf '%s\n' "bash $W/dr4std/imbh_diag/test_X/run_X.sh all" | ssh -o BatchMode=yes astro-node-1Y "$W/launch.sh imbh_testX"
```
(`run_X.sh axisym` for the main pair only, `t400` for the optional pair.) Read: `cat $W/dr4std/imbh_diag/test_L/compare_L.json`,
`python $W/dr4std/imbh_diag/test_L/compare_L.py`; `$W/dr4std/imbh_diag/test_X/compare_x.json` and `results.json`;
logs `test_L/logs_L_*.log`, `test_X/driver_fin*.log`.
