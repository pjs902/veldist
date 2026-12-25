# 08 — Integrity of the paper-1 baseline grid (`dr4std/grid`, 184 models)

Audit done 2026-12-16, 18:55–19:25 UTC. Everything on the node was read-only, apart from the new prepared-scripts folder `$W/dr4std/rerun_top/`.
`W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat`, `G=$W/dr4std/grid/NGC5139_output`.
Checks ran over ssh on astro-node-10 as short single-core python. The ranking Monte Carlo ran on the laptop and took seconds.

## Summary

1. **No row of the grid is affected by the chi2_ext `+=` bug. No correction is needed.** This is verified three independent ways (§1).
   The strongest check: for all 184 rows, the table's `chi2` and `kinchi2` are **bit-identical** to the `chi2_tot` and `chi2_kin` that the weight solver wrote into each model's own `orbit_weights.ecsv` at solve time.
   A doubled row would sit at 2× its file value.
2. **The 12-12 edit of the Round-1 table changed no completed row.** It removed the 9 still-pending iter-2 proposals before the pooled restart (§1d).
3. **Mixed code does not affect the top 10, but realisation noise does.**
   - All 20 best rows are turbo. The best legacy row is rank 70 (kinchi2 562,184), 8.9k behind the best. The measured legacy→turbo shift is −112 ± 638 (max |Δ| 1,064), so no legacy row can move into the top 10.
   - Turbo's own seed-to-seed scatter, measured on one model, is σ ≈ 3.0k, which is larger than the 2.8k spread of the top 10. The **identity of the best model and the order of the top 10 are not robust** (§2).
4. **A minimal rerun is designed but not launched.** It re-integrates the top 5 under turbo with 2 new seeds each, plus a seed-4242 replay of the best model and a 4th seed for it: 12 models, about 4–5 h on one 64-core node, about 20 GB (§2c).
5. **Code and config of every row (§3):** iters 0–1 used 6aa90a7; iters 2–5 used dynamite-pool; both used the legacy Fortran from `dynamite-escape-feasibility`. Iters 6–16 used dynamite-turbo e7596e8 with its own Fortran. The physics/science config is identical across all three phases.
6. **Side findings:**
   - The grid's LVM input has **PSF σ = 1.0″** (`lvm_kins.ecsv`). That is not the PSF = 0 rule, which the user set on 12-12, after this grid started (12-10).
   - `dr4std/grid/config.yaml` is still the *pooled (legacy-Fortran)* config. The turbo rows were run from `config_turbo_v3.yaml` by the BAPE runner, and `switch_to_turbo_v3.sh` was never run. Anyone who restarts `grid_run.py` there would silently go back to legacy Fortran.

## 1. chi2_ext double-count bug

**The bug.** It lives in `dynamite-6aa90a7/dynamite/model_iterator.py:379-386`, inside `ModelIterator.reattempt_failed_weights`:

```python
chi2, kinchi2, kinmapchi2, chi2_ext, time = output[i]   # TOTALS from get_missing_chi2_ext (already include chi2_ext)
all_models.table[row]['chi2'] += chi2                   # -> doubles the whole chi2, not just the ext term
all_models.table[row]['kinchi2'] += kinchi2
```

- A row that goes through this path ends up at **2× its true kinchi2, even when the ext term is 0**.
- The grid's Chi2Ext (`EscapeVelocityChi2Ext`) has `weight: 0.0`, so `chi2_ext_added` = 0 in every done row. The weight therefore does not protect against the bug.
- dynamite-pool (`:390`) and dynamite-turbo (`:391`) already assign with `=`, which is correct.

**Which rows could have gone through it?** None:

a. **Code path.**
   - `reattempt_failed_weights` runs only once, at the start of `ModelIterator.__init__/run` (`:259`, gated on `reattempt_failures`, default True).
   - Its chi2_ext branch acts only on rows whose `chi2_ext_added` is NaN.
   - 6aa90a7 started three times, and none of the starts can have had a pending row to act on:
     - `dr4std/grid/dynamite20261210-074127343130.log` (07:41) died while reading the input data, before it read any table. Its last line is the rvs bins check, and it has no AllModels line.
     - `…074215679117.log` (07:42:17) logged "No previous models".
     - `…074525364580.log` (07:45:28, l.1049) logged "No previous models".
   - The R1 run then ran without restarting until it was killed (`logs/dr4grid.exit` = 143, 12-12 15:46).
   - Every later start used pool or turbo code, which has `=`.
   - No log contains "Reattempting". I grepped all of `logs/dr4grid*.log` and `dr4std/grid/dynamite*.log`.
b. **Which code ran each iteration** (by per-model config md5, §3). Only iters 0–1 (18 rows) ran on 6aa90a7. Iters 2–5 ran on dynamite-pool, whose PYTHONPATH is in `jobs/dr4grid_r2.sh` and whose config matches `config_pooled.yaml` by md5.
c. **Empirical check, all 184 rows.**
   - Every model directory holds `orbit_weights.ecsv`, whose header `meta` has `chi2_tot` and `chi2_kin` as written by the solver.
   - For **184/184 rows**, table `chi2 == chi2_tot` and `kinchi2 == chi2_kin` exactly (max relative difference 0).
   - Also for 184/184 rows, the orblib's `datfil/orblib_parset.md5` equals the md5 recomputed from the table row (recipe from `Orblib._orblib_parset_hash`). So no row points at another parameter set's library.
   - This matters because the pending legacy proposals in iters 2 and 6 left `orblib_002_*` and `orblib_006_*` directory names that the later runs reused with new parameters (§1d). The hash check shows no stale library was picked up.
   - `tube_box_done` is older than `time_modified` for every row.
   - **Row 8** (`orblib_000_008/ml03.32`, kinchi2 1,390,149, 2.5× the median) is genuine, not a doubled row:
     - it equals its file value;
     - it is an iter-0 Sobol corner point (m_bh 8.8e4, q 0.295, ml 3.32).
d. **12-12 edit of the Round-1 table.**
   - `all_models_r1_18done_backup.ecsv` (12-12 15:47) has 27 rows: the 18 done rows of iters 0–1 and 9 pending iter-2 proposals (NaN chi2, `orblib_done False`).
   - The pooled restart at 15:49 read **18 models** (`dynamite20261212-154930112345.log` l.1050). So the 9 pending rows were removed from the live file by hand before the launch.
   - The 18 kept rows are identical, column by column, to the backup and to the current table.
   - BayesOpt then proposed 8 new iter-2 models. They reuse the directory names `orblib_002_000…007` but have different parameters; the hash check in (c) shows that reuse is clean.
   - `all_models.ecsv.bak_pre_turbo_52done` (12-14 05:44) is the same story at the legacy→turbo switch:
     - its 52 done rows are identical to the current table;
     - its 10 pending legacy iter-6 proposals were replaced by 12 BAPE proposals.
   - **Nothing computed was altered by either edit.**

**Corrected table: none needed.** The `kinchi2` values in `$G/all_models.ecsv` stand as they are.

## 2. Mixed code and ranking robustness

### 2a. Measurements

| quantity | value | source |
|---|---|---|
| top-1 / top-5 / top-10 kinchi2 | 553,258 / 555,382 / 556,066 | `$G/all_models.ecsv` |
| best legacy row | rank 70, 562,184 (`orblib_005_004/ml02.82`) | same |
| legacy rows in top 20 | 0 | same |
| turbo − legacy, same model, same seed 4242, n = 12 grid rows from iters 0–2 | mean −112, SD 638, range −1,064…+1,033 (≤0.17%) | `experiments/fitstat/speed/validation_data/run12_v3_summary.json`; the reference values equal the grid table exactly |
| legacy replay of `orblib_002_002`, same seed | −1,302 vs grid | `$W/logs/m06_legacy_rep1.log` |
| **turbo, `orblib_002_002` (kinchi2 ≈ 670k), 5 realisations** (arguments read from each run's own `config.yaml` and `all_models.ecsv`). Grid ml is 3.0390793 | seed 4242, ml exact: **667,636** (run12) · seed 4243, ml exact: **669,503** (`m06_seed_only`) · seed 4242, ml×(1+1e-6): **671,626** (`m06_ml_only`) · seed 4243, ml×(1+1e-6): **672,974** (`m06_replica`) · seed 4244, ml×(1−1e-6): **675,357** (`m06_rep2`) → **SD 3.0k, range 7.7k** | `$W/dr4std/inv/fix_interp/m06_*/`, `$W/logs/m06_*.log`, run12 |
| turbo determinism at a fixed seed | `m00_v3` (seed 4242, `run_one_v3.py` with solver overrides) gives 611,389.6721222932, bit-identical to run12's v3 value for `orblib_001_001`. I did not verify whether run12 simply reused the `m00_v3` output, so the rerun keeps a seed-4242 control | `fix_interp/m00_v3/NGC5139_output/all_models.ecsv`, run12 |
| earlier turbo comparison | `validation_data/models_cmp.json`: n = 11, turbo − legacy mean +249, SD 929, range −725…+2,380. It disagrees with run12 for the same models (e.g. `orblib_001_001` +225 vs +1,033). I could not tell which turbo build produced it; it is presumably pre-v3 and superseded by run12 | `experiments/fitstat/speed/validation_data/models_cmp.json` |
| turbo, `orblib_001_001` (≈610k), seeds 4242 vs 4243 | 611,390 vs 609,303 (Δ 2.1k) | `$W/logs/m00_v3.log`, `m00_replica.log` |

**How to read these numbers.**

- **The legacy→turbo offset is small next to the realisation noise.** The legacy Fortran is not even reproducible at a fixed seed (−1.3k on replay). Its orbits carried the DOP853 step size and the ran1 stream from one orbit to the next, so results depended on how the orbits were chunked.
- **Turbo is deterministic per seed.** It re-seeds per orbit from `random_seed + 7919·orbit` and resets the step size (`orblib_f_new_mirror.f90:401-425`).
- **The noise is chaotic sensitivity, not only the seed.** A 1e-6 relative change in ml, which rescales the potential the orbits are integrated in, moves kinchi2 by +4.0k at seed 4242 and by +3.5k at seed 4243. That is as much as changing the seed. The seed is one way to sample this sensitivity; a tiny ml or potential nudge is another.
- **What varying the seed does in this config.**
  - The config uses `initial_conditions: actions`, so the orbit ICs come from a deterministic AGAMA action-space grid. **`random_seed` does not move the ICs.**
  - The seed changes each orbit's sampling-phase offset and the PSF Gaussian deviates. The PSF deviates matter only for LVM, the only set with σ > 0.
  - There is therefore no separate "orbit-IC seed" knob in this config. The seed realisation is the available noise probe, and it is the one that matters for the grid.
- **Caveats on the 3.0k figure.**
  - It comes from one model, far from the optimum (q = 0.24).
  - All `m06_*` and `m00_*` runs used `config_pooled.yaml` with the turbo Fortran and solver overrides (`admm_tol 1e-10`, `keep_uncompressed`, `parallel_start_grid False`). Those affect the NNLS convergence, not the orbits. `m00_v3` reproducing run12 bit for bit says they do not move kinchi2.
  - **The noise floor at the optimum is not measured.** Measuring it is the main purpose of the rerun.

### 2b. Ranking robustness (Monte Carlo)

Method: add independent N(0, σ) to all 184 kinchi2 values, 20,000 draws, laptop.

| σ | P(grid #1 is best) | P(grid #1 in top-10) | rows with P(top-10) ≥ 5% | max P(top-10) of any legacy row |
|---|---|---|---|---|
| 640 (code offset only) | 0.88 | 1.00 | 16 | 0 |
| 1,500 | 0.44 | 0.96 | 29 | 5e-5 |
| 3,000 (measured turbo seed SD) | 0.18 | 0.68 | 48 | 0.007 |

**Verdict:**

- The top-10 set is robust against the legacy/turbo mix: no legacy row has a real chance at any σ.
- The best model and the top-10 order are **not** robust if σ ≈ 3k at the optimum. Ranks 1–10 then each have P(best) of only 3–18%.
- Do not quote "the best model" or Δχ² differences of order ≤3k between grid models (e.g. IMBH vs no-IMBH at fixed other parameters) until 2c has measured σ at the optimum.
- One more implication: the GP/BAPE surrogate's noise term should be about σ², not near zero. Section B4 of 07-priorities records GP noise collapsing to 35 against ~880.

### 2c. Rerun design (prepared, NOT launched)

**Models:**

| grid rank | directory | iter | m_bh | q | ml | kinchi2 |
|---|---|---|---|---|---|---|
| 1 | `orblib_012_002/ml02.91/` | 12 | 16,498 | 0.588 | 2.908 | 553,257.75 |
| 2 | `orblib_007_001/ml02.91/` | 7 | 12,287 | 0.472 | 2.915 | 554,663.03 |
| 3 | `orblib_013_010/ml02.88/` | 13 | 27,469 | 0.455 | 2.876 | 554,703.30 |
| 4 | `orblib_011_003/ml02.88/` | 11 | 10,315 | 0.512 | 2.883 | 555,247.95 |
| 5 | `orblib_007_003/ml02.86/` | 7 | 19,339 | 0.555 | 2.865 | 555,382.04 |

All five are already turbo. The point of the rerun is the seed noise, not the code.

**Runs (12 model integrations):**

| group | seed | models | purpose |
|---|---|---|---|
| 1 | 4242 | rank 1 | reproducibility control: must give 553,257.75 to ≲1 (ADMM threading only). If not, stop |
| 2 | 4243 | ranks 1–5 | 2nd realisation |
| 3 | 4244 | ranks 1–5 | 3rd realisation |
| 4 | 4245 | rank 1 | 4th realisation of the best model, for a direct σ at the optimum |

That gives every top-5 model 3 realisations (grid + 2) and the best model 4.
**What the rerun can decide.** With σ ≈ 3–4k, three realisations give a per-model standard error of about 2k. That is the whole top-5 spread, so ranking by the mean will **not** separate these models. The rerun's real deliverables are:

- (a) the seed-4242 reproducibility control;
- (b) σ at the optimum, from 4 realisations of rank 1 and 3 of each of ranks 2–5.

Decision rule after the rerun:

- **σ ≳ 1.5k:** "the best model" is not a meaningful quantity. Report the top-N as indistinguishable, and give σ² to the surrogate as its noise term.
- **σ ≲ 500:** per-model ranking makes sense; rank by the per-model mean.
- **In between:** report both, and widen the rerun only if a paper claim depends on the order.

**Files on the node** (`$W/dr4std/rerun_top/`):

- `run_rerun.py` — driver.
  - Loads `dr4std/grid/config_turbo_v3.yaml` **verbatim**. The only changes are `orblib_settings.random_seed` and `io_settings.output_directory`; none of the fix_interp solver overrides are applied.
  - Copies the exact parameter values from the grid table into a fresh `all_models.ecsv`.
  - Checks each row's parset md5 against the grid orblib's `orblib_parset.md5`.
  - Runs one `PooledModelIterator.run_iteration()` with a no-op generator, the pattern the BAPE runner and `run_one_v3.py` use.
  - Refuses to reuse an existing output directory.
  - **One output directory per seed** (`seed<N>/`): the parset hash excludes the seed, so a shared directory would silently reuse the first seed's library.
- `run_group.sh SEED DIR…` — reproduces the BAPE subprocess environment:
  - `PYTHONPATH=$W/dynamite-turbo`, `OMP/MKL_NUM_THREADS=16`, with the KMP/GOMP variables unset;
  - refuses to start if an `orblib_new_mirror` already runs on the node;
  - logs node memory every 60 s to `seed<N>/mem.log`.
- `run_all.sh` — groups 1→4 in sequence on one node.

**Checks done:**

- `bash -n` on both shell scripts passed.
- `run_rerun.py --dry-run --seed 4243 --dirs <top5>` passed: 5/5 parset hashes match.
- **Not run:** the `Configuration` → `run_iteration` part, because running it would integrate. It is the same call sequence, with the same `PYTHONPATH=$W/dynamite-turbo`, as `active_gp_inference.py:_run_pooled_iteration_subprocess` and `fix_interp/run_one_v3.py`. Both completed (`launch_val3_noise.sh`, the BAPE rounds).

**Launch** (after the usual load/memory check; the user's decision):

```bash
ssh astro-node-1X 'W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat; $W/launch.sh rerun_top "bash $W/dr4std/rerun_top/run_all.sh"'
# or in parallel on two nodes (wall ~2.5 h):
#   node A: run_group.sh 4242 <rank1>; run_group.sh 4243 <top5>
#   node B: run_group.sh 4244 <top5>; run_group.sh 4245 <rank1>
```

**Footprint, from past runs:**

- **Turbo integration:** about 8.5–9.3 core-hours per model.
  - Sources: `pool_timings_iter12.json` (chunk_wall_sum 30.5–33.4 ks) and run12 (`int_cpu_h` 8.97).
  - In isolation: about 34 min integration wall and 14 min NNLS (run12 m00).
- **A full 12-model iteration on 64 cores:** 2.41 h. That is the run12 validation, and the grid's iter 12 took 8,692 s.
- **Estimate for `run_all.sh` (sequential groups):** about 0.8 + 1.2 + 1.2 + 0.8 ≈ **4–5 h wall on 64 free cores**, about 110 core-hours in total.
- **Disk:** 1.6 GB per turbo model (`du orblib_012_002`), so about **20 GB**.
- **Memory: never measured** for this config. The grid ran 12 concurrent models on node-11 without OOM; groups here run at most 5. `mem.log` will record it. Node-10 shows 707 GB total, 636 GB available now.

## 3. Code and config per row

Row counts by iteration (`which_iter`): 9, 9, 8, 8, 7, 11 (iters 0–5), then 12 for each of iters 6–16, giving 184.

Provenance was established per model from:
- the config file copied into each `models/orblib_*/ml*/` directory, matched by md5 to the grid-directory configs;
- the presence of `interpolgrid_v3`, which only turbo writes;
- the job files.

| iters | rows | Python (PYTHONPATH) | Fortran (`legacy_settings.directory`) | config (md5 match) | iterator | launched by |
|---|---|---|---|---|---|---|
| 0–1 | 18 | `$W/dynamite-6aa90a7` @ 6aa90a7 (clean; GitHub `feature/pm-fit-statistic`) | `pesmith/dynamite-escape-feasibility/legacy_fortran` @ 3a581f4 (Fortran clean; binary `orblib_new_mirror` mtime 11-05) | `config_split_r1_backup.yaml` (f58f2e53) | SplitModelIterator | `jobs/dr4grid.sh` (12-10 07:44 → killed 12-12 15:46) |
| 2–5 | 34 (8+8+7+11) | `$W/dynamite-pool` @ fcecd2f (clean, not on GitHub) | same escape-feasibility Fortran | `config_pooled.yaml` = current `config.yaml` (a98cd584) | PooledModelIterator | `jobs/dr4grid_r2.sh` (12-12 15:49 → 12-14 ~05:50) |
| 6–16 | 132 (11 × 12) | `$W/dynamite-turbo` @ e7596e8 (clean, not on GitHub) | `$W/dynamite-turbo/legacy_fortran` (binary 12-13 12:55, after the last source edit 12:55; `libfast_orblib.so` 12:54) | `config_turbo_v3.yaml` (ff3ac460) | PooledModelIterator via `active_gp_inference.py` subprocess | `jobs/dr4grid_bape_n11{,_r2..r5}.sh` (12-14 07:29 → 12-15 16:57) |

**Config differences between the three phases (full flattened diff).**

- **No science key differs:** same data, parameter ranges, orbit library (nE/nI2/nI3 30/25/20, dithering 3, logrmin −0.5, `random_seed` 4242, action ICs), regularisation and escape settings.
- **split → pooled:** iterator and chunking keys only.
- **pooled → turbo_v3:** the Fortran directory, chunking/compression flags (`defer_orblib_compress`, `qgrid_light_only`, `parallel_start_grid`), and three solver keys that can change kinchi2 slightly: `admm_precision: float64`, `gram_active_cols: True`, `gram_syrk_dtype: float64`.
- **The turbo Fortran also changes the physics numerics:**
  - the C² tricubic potential interpolant (320×56×32) with analytic BH/DM;
  - per-orbit seeding and step-size reset;
  - the dither RTOL inheritance.

  Together these make the −112 ± 638 shift.
- The iter-6 orbit libraries were started by the killed BAPE launch r1/r2 (two writer pids in `orblib_006_004/infil`, 07:30/07:31). They were completed by r3/r4 under the same turbo code; the hashes match.

## Not checked / limits

- **I did not recompute kinchi2 from saved orbit weights and the orbit library.** Each library is 1.6–17 GB of bz2, beyond the <3-min single-core budget. The table-vs-weights-file identity and the code-path argument stand in for that recomputation.
- **Seed noise is measured on 2 models away from the optimum**; the noise at the optimum is unknown.
- **Whether the escape-feasibility Fortran binary (built 11-05) matches its source at 3a581f4** is not verified.
- **Peak memory per turbo model** is unknown.
- **I stopped two of my own stray recursive greps** on node-10 (pids 3574632 and 3575986). They walked `$W`, including 1.2 TB of models, for about 2 min. Nothing else was touched.

## Decisions for the user

1. Launch the rerun (`rerun_top/run_all.sh`, about 4–5 h on one node, about 20 GB), or a variant with more models (each extra model-seed costs about 9 core-hours).
2. LVM PSF σ = 1.0″ in this grid's input versus the PSF = 0 rule. Either accept it for paper 1 (it predates the rule) or carry it into grid v2.
3. Before anyone restarts `dr4std/grid`, `config.yaml` should be made to point at turbo, or `grid_run.py` should be retired for this grid.
4. Commit the `=` fix in `dynamite-escape-feasibility` (already flagged in 03). It does not affect this grid.
