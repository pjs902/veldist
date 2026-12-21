# Test O: orbit types and weights, decoupled-sBH models (2026-12-20)

Question: why does replacing the inner dark mass (fin1_mbh100, kinchi2 10832.3) by a 15k point mass (fin0_mbh15000, 10903.3) cost +71, located at HST 30-300", when the enclosed mass beyond 10" is identical? Hypotheses: (A) the point mass changes the orbit library available far out (box orbits in the triaxial potential), (B) the weight-solver regulariser (pearson_kl_mrad, lambda 0.5) reacts to the changed library.

Data: `$W/dr4std/imbh_diag/decoupled_sbh/out_fin{0,1}`, solved weights and `orblib{,box}.dat_orbclass.out` (time-averaged lx, ly, lz, r, Vrms^2 per dithered orbit). Code: `experiments/fitstat/imbh_diag/test_O/` (copy on node: `$W/dr4std/imbh_diag/test_O/`). Everything below was measured; part 2 and 3 were prepared but not run.

## Measured (orbit_types.py, summ.py; read-only, numpy)

Class from lambda = L/(r vrms) per dithered orbit, threshold 0.25: S = short-axis tube, L = long-axis tube, B = rest. Weights are mass fractions (sum 1). Shell = orbit mean radius in arcsec.

| model | kinchi2 | nnz orbits | ridge KL penalty | HST dchi2 vs fin1 per shell (<10 / 10-30 / 30-100 / 100-300 / >300) |
|---|---|---|---|---|
| fin1_mbh100 | 10832.3 | 4684 | 6.37 | 0 |
| fin0_mbh100 | 11056.2 | 5028 | 6.26 | +14.8 / +28.3 / +135.6 / +110.2 / -13.4 |
| fin0_mbh15000 | 10903.3 | 4443 | 6.14 | +0.3 / +3.0 / +22.8 / +50.3 / +2.9 |
| fin0_mbh30000 | 11022.6 | 4356 | 6.34 | -0.1 / +25.7 / +26.8 / +59.6 / +25.9 |
| fin0_mbh45000 | 11413.8 | 4202 | 6.29 | +6.0 / +84.5 / +149.7 / +158.1 / +59.1 |

Weight by class in the 100-300" shell (fin1 / 15k / 30k / 45k): S tube 0.186 / 0.183 / 0.184 / 0.184; L tube 0.0197 / 0.0199 / 0.0212 / 0.0224; B in tube lib 0.086 / 0.089 / 0.086 / 0.087; box lib 0.0096 / 0.0080 / 0.0061 / 0.0065 (fin0_mbh100: 0.0117). Box weight at 30-100": 2.8e-4 / 2.8e-5 / 1.3e-5 / 0.9e-5. Box weight beyond 300": 0.0385 in all. Weight inside 30" is below 2e-4 of the total in every model.

Library classes: tube-library S fraction at 100-300" is 0.404 / 0.406 / 0.411 / 0.414, L fraction 0.142 / 0.138 / 0.138 / 0.136. Box-library orbits with a tube-like lambda: at most 0.3% in all models, no trend. Library sizes per shell shift by under 6% (energy grid follows the central mass).

## Reading

1. Hypothesis A is not supported at the level the class data can test. S/L/tube-B weight fractions differ by under 3% between fin1 and 15k at 30-300". The only systematic change is box weight at 100-300" (-17% for 15k, -37% for 30k, relative to fin1), 0.16 to 0.35 percentage points of total mass, about 3% of that shell. Time-averaged L cannot see chaos or boxlet conversion (both average to lambda near 0), so "box orbits became irregular" is untested, not excluded.
2. Model dispersion at 30-400" barely moves (HST sPM, fin1 vs 15k: 19.397 vs 19.367 at <60", 17.975 vs 17.958, 16.026 vs 16.019, 14.381 vs 14.380 km/s, i.e. 0.15% to 0.0%) while chi2 rises by 50 at 100-300". The penalty is therefore not a dispersion offset; it is in the shape of the velocity distributions, or sits in a few apertures. Aggregated moments cannot say which.
3. Hypothesis B: the ridge KL penalty is the same to 4% in all models (6.1 to 6.4), so the regulariser is not paying a different price. This does not test whether lambda changes the chi2 difference. Number of active orbits falls with point mass (5028, 4684, 4443, 4356, 4202), as fewer shapes are available at fixed budget; this is consistent with either A or a solver preference.
4. Per-orbit weight differences between models are not informative (NNLS picks different sparse sets: sum |dw| over tube orbits is 0.66 to 0.90 against 0.95 total).
5. fin0_mbh45000 and fin0_mbh100 are both worse than 15k; chi2 is not monotonic in M_BH (15k < 30k < 45k, 100 worst), so the penalty is not a simple "more central mass = worse" trend either.

## Not yet run (decisive tests, heavy)

Part 2, per-aperture chi2 and model vs observed moments (mean, sigma, kurtosis per aperture) for fin1_mbh100, fin0_mbh15000, 30000, 45000, fin0_mbh100: `perap_chi2.py` patches `score_one_model` (one inserted line) and keeps the kinchi2 assertion. An interactive attempt did not finish: node 10 had load 131 on 96 cores, and loading the configuration alone took over 170 s. Launch: `$W/launch.sh imbh_testO_perap < experiments/fitstat/imbh_diag/test_O/run_perap.sh` (2 processes, about 3 cores each, under 10 GB each, expected 5 to 10 min on a quiet node). Output `perap_fin{0,1}_mbh*.npz` (c_ap, h_model, h_obs, rbin, n_stars) in the test_O directory; difference c_ap between models, group by rbin 30-100 and 100-300", compute moments from the histograms.

Part 3, hypothesis B: re-solve the weights on the existing libraries (symlinked, originals untouched) with ridge_kl_lambda = 0 and 2 (baseline 0.5): `prep_resolve.py` already ran (4 output dirs, 4 configs, `resolve_driver.py`). Launch: `$W/launch.sh imbh_testO_resolve < .../run_resolve.sh`, weights only, 2 processes at a time, about 76 cores peak, 10 to 15 min per batch, 16 models. UNTESTED end to end (driver reuse of orblib_done rows follows model_iterator line 339). Read: kinchi2 of fin0_mbh15000 minus fin1_mbh100 at each lambda; if the +71 shrinks strongly at lambda 0 the regulariser is responsible, if it stays the library is.
