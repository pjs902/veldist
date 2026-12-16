# 10 — Speed-up audit: pipeline and I/O layer

Scope: energy-graded chunking and PooledModelIterator, pipelined NNLS orchestration (not the solver maths), 16 MB streaming reads (I/O wrapper only), 8 MB streamed `merge_files`, `qgrid_light_only`, the uncompressed-`.dat` done check, AllModels bookkeeping, chi2_ext handling, RNG/seed determinism across chunks, and thread-pinning environment variables.

Code audited: `git diff 6aa90a7 e7596e8` in /Users/pesmith/research/dynamite. 6aa90a7 is the parent of fcecd2f, and the node checkout dynamite-6aa90a7 is at 6aa90a78f98e. The node dynamite-turbo checkout is at e7596e86671e with a clean tree, so it is production. Line numbers below refer to e7596e8. In the hunk table, "old" means 6aa90a7.

All runs and checks I made used single core on astro-node-10, read-only against production. Scripts and outputs are in `W/audit_turbo/pipeline/` (W = /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat).

## Summary verdict

**Not clean. One real finding goes against the "exact" claim.** The rest is either exact (verified or argued from code) or latent and not triggered in production.

1. **The turbo Fortran breaks chunk invariance whenever a PSF is non-zero, and production has one (LVM, 1.0").**
   - Measured with the production executable and production inputs (orblib_016_011, tube orbits 7501–7502):
     - integrating them as one process and as two 1-orbit chunks merged by the production `merge_files` gives different SHA-256 for every stream (qgrid, losvd_hist, pm_hist, orbclass);
     - with LVM psf set to 0, all four streams are bit-identical;
     - the legacy executable used for iterations 0–5 (dynamite-escape-feasibility) is bit-identical **with** psf = 1.0.
   - Cause: commit ab3d782 rewrote `random_gauss` (orblib_f_new_mirror.f90:105-146). It now uses a `save`d xoshiro state plus a 65,536-entry pool, filled once per process from `ran1`. Neither is re-seeded by the per-orbit reseed at :402-429.
   - So the turbo libraries for iterations 6–16 depend on the chunk layout. Each is still a valid Monte Carlo realisation, not a biased one, but the "bit-identical to unchunked" statements are false for production:
     - orblib.py docstring of `get_orbit_library_chunked`;
     - the config comment "Byte-for-byte SHA-256 identical … zero science change";
     - TURBO_NOTES.
   - Its effect on kinchi2 is not measured. Test T4 below measures it.
2. **The production LVM PSF is 1.0", which conflicts with the user's rule "HST and LVM PSF = 0" (07-priorities A6).**
   - It is set in `input/NGC5139_dr4grid_xeast/lvm_kins.ecsv` meta (`PSF: sigma [1.0]`) and appears as line 17 of every orblib.in, in iteration 3 and in iteration 16 alike. HST, MUSE, Gaia and RVS are 0.0.
   - With LVM psf = 0, finding 1 disappears: `psf_needs_conv` would be false and the RNG would not be touched.
3. **`qgrid_light_only` is exact for everything any χ² or mass constraint uses, but it drops information.**
   - Light-only density is bit-identical to component 0 of the full 16-moment grid. I measured this on two production orbits and it also follows from comparing the old and new `qgrid_store` code.
   - The only consumers of moments 1–15 are `read_orbit_intrinsic_moments` (orblib.py:3283), `get_model_intrinsic_moment_constructor` (:3700) and plotter.py:2778. These now raise an error (orblib.py:2681) for all **132 turbo libraries** (iterations 6–16 have `size_ql = 1`; iterations 0–5 have 16).
   - Intrinsic anisotropy or velocity-moment products for any turbo model therefore need re-integration.
4. **Bookkeeping is clean on disk.** Checked across all 184 rows of `dr4std/grid/NGC5139_output/all_models.ecsv`:
   - no duplicate directories;
   - no duplicate parameter rows;
   - no NaN parameters;
   - all rows `all_done`;
   - `orblib_parset.md5` matches a hash recomputed from the row for 184/184;
   - table chi2/kinchi2 equal the `orbit_weights.ecsv` header values (chi2_tot / chi2_kin, plus chi2_ext_added) **exactly**, with max |Δ| = 0.0 for 184/184. **No row is doubled.** That settles B2 from data: the legacy `+=` double-count never fired in this grid, and `chi2_ext_added = 0.0` everywhere because the escape term has weight 0.
   - **Rows have been overwritten, though not in a way that corrupted results.** Rows 0–51 are identical (chi2, kinchi2, directory, time_modified, parameters) to `all_models.ecsv.bak_pre_turbo_52done`, and rows 0–17 to `all_models_r1_18done_backup.ecsv`. Every `orbit_weights.ecsv` for iterations ≤ 5 was written before the turbo start (latest 12-14 05:44; the first turbo run started 07:29), so no legacy row was re-solved by turbo code.
   - However, the pre-turbo table held 10 pending iteration-6 rows (bak rows 52–61, legacy-pool round 6; ICs computed 05:45 and integration under way at 05:51 per dr4grid_r2.log). They were dropped, and the turbo run **reused their directory names `orblib_006_000…009` for different parameter sets**: none of the 10 old parameter sets appears in the current table.
   - The directories were evidently wiped first: no legacy-format `interpolgrid` remains, and all `begin*.dat` are from 12-14 07:31. So the libraries are the turbo ones (also shown by qgrid `size_ql = 1` and md5).
   - The code would **not** have protected this case. (i) Initial conditions are reused whenever `begin*.dat` exist and `ics_match_settings` is true. Its fingerprint (start_grid.py:61-66) covers only the grid settings, not the potential, and Phase 1a (model_iterator.py:1222-1225) skips IC generation whenever the files exist. (ii) Finalize keeps existing merged files and stamps the new md5 (#23).
5. The new chi2_ext code is correct. Both legacy bugs are fixed, in fcecd2f already:
   - the `+=` → `=` at model_iterator.py:390;
   - the whole-column `chi2_ext_added` overwrite → `[row]` at :937.

**Provenance: the 184 models are three code paths, not two.** Derived from infil chunk tags, qgrid headers, jobs/*.sh and logs:

| which_iter | rows | code (PYTHONPATH) | Fortran exe | chunks (box/tube) | qgrid size_ql | psf-RNG chunk-invariant |
|---|---|---|---|---|---|---|
| 0–1 | 18 | dynamite-6aa90a7, SplitModelIterator | dynamite-escape-feasibility | 2 / 2 uniform | 16 | yes (measured) |
| 2–5 | 34 | dynamite-pool = fcecd2f, PooledModelIterator | dynamite-escape-feasibility | 24 energy_graded / 4 | 16 | yes (measured) |
| 6–16 | 132 | dynamite-turbo e7596e8, PooledModelIterator via active_gp_inference.py subprocess | dynamite-turbo | 16 mild_graded / 12 | 1 | **no** (measured) |

## Hunk-by-hunk table

Legend:
- EXACT: bit-identical by construction or by measurement.
- ROUNDOFF: differs only at round-off.
- APPROX: a deliberate approximation.
- BUG: a defect.
- LATENT: a defect not triggered in production.
- UNCLEAR: not settled.
- n/a: no effect on numbers.

| # | file:line (e7596e8) | change | class | evidence |
|---|---|---|---|---|
| 1 | model_iterator.py:385-395 | `reattempt_failed_weights`: `+=` → `=` for totals from `get_missing_chi2_ext` | EXACT (fix) | `get_missing_chi2_ext` (:422-443) returns weight-file χ² + ext, so assignment is right. Data: 184/184 table χ² equal weight-file χ² + chi2_ext exactly |
| 2 | model_iterator.py:937 | `table['chi2_ext_added'] = x` → `[row] = x` | EXACT (fix) | Legacy overwrote the whole column. After any weights-phase write it set every row to NaN, so `update_model_table` (model.py:205) and `reattempt` re-added ext to all rows. Harmless in this grid only because ext ≡ 0 |
| 3 | model_iterator.py:990-1005 | `_init_weight_worker`: sets MKL/OMP env and calls threadpoolctl inside forked NNLS workers | UNCLEAR | The same file at :842-844 says workers must not touch threadpoolctl ("post-fork scan can SIGABRT a child once the parent, e.g. botorch, has used it"). Production runs it in a fresh, torch-free subprocess (active_gp_inference.py:817-851), so there is no observed failure. Whether thread count changes NNLS results is for the NNLS layer |
| 4 | model_iterator.py:1035-1070 | `_solve_weights_only` (weights only, on a finished library) | EXACT | Same calls as `create_and_run_model` with get_weights. Non-RuntimeError exceptions are caught at the harvest step (:1361-1369) and written as failed |
| 5 | model_iterator.py:1072-1083, 1209-1242 | Phase 1a: parallel action-space ICs, `Pool(min(n,16,8))`, `OMP_NUM_THREADS = ic_threads` (8 in production), before any build claim | UNCLEAR (determinism); n/a (race in production) | IC code (start_grid.py) is unchanged; only the thread count differs. Agama thread-determinism not shown, see test T3. `_prepare_ics_only` also writes a duplicate set of chunk .in files tagged with the IC worker's pid (both sets present in orblib_016_011/infil). They are unused and identical in bounds |
| 6 | model_iterator.py:1085-1115 | `_spawn_chunk`: deletes stale same-tag outputs, then `Popen` of the Fortran with stdin = chunk .in; adds `DYNAMITE_QGRID_LIGHT_ONLY` env | EXACT | Same executable and inputs as the legacy chunked bash script |
| 7 | model_iterator.py:1123-1207 | `run_iteration` setup: stranded-row resurrection, directory assignment, can-chunk probe falling back to Split | EXACT | Same logic as `ModelInnerIterator.run_iteration` (:575-706) |
| 8 | model_iterator.py:1244-1320 | Phase 1b: `prepare_chunked_build` per library, per-model LPT queue | EXACT | Scheduling order does not enter results when each chunk is chunk-invariant (but see #24) |
| 9 | model_iterator.py:1344-1395 | NNLS `Pool` created before threads; harvest writes the table and saves after each solve | EXACT | Each row is written once by its own solve. 184/184 rows consistent |
| 10 | model_iterator.py:1396-1420 | finalize harvest: `orblib_done=True` and queue solve, or write failed | EXACT | — |
| 11 | model_iterator.py:1421-1490 | chunk harvest: rc≠0 → model failed, siblings terminated, `abort_chunked_build`; all done → `finalize_chunked_build` | EXACT, with one guard to note | **Can a partial chunk be mistaken for done?** Chunks from a *killed* process are never merged: the next attempt uses a new pid tag, and `_spawn_chunk` deletes same-tag leftovers. Within an attempt, `rc == 0` is **not** sufficient. The Fortran's `stop 'Abort, No backup orbit stored'` (f90:697) and `stop "integrator: …"` (:662, :668) exit with status 0 under gfortran, leaving a stream with no closing record. The real guard is the qgrid orbit-count check at merge (orblib_chunks.py:196-215). It raises, `finalize` fails, and the model is marked failed. losvd_hist and pm_hist have no count check of their own; they are covered only because qgrid is merged in the same `merge_chunks` call. **Failed orbits:** the give-up path (f90:694-700) copies the last successful trajectory (`pos_old`). That trajectory comes from the same orbit's previous dither, or from the previous orbit for dither 1. At a chunk's first orbit there is none, so the run aborts rather than differing silently. Production logs: iterations 0–5 have 31 failed-orbit lines in 19 of 104 family logs; iterations 6–16 have 0 |
| 12 | model_iterator.py:1492-1505, orblib_chunks.py:598-636 | interpolgrid gating: chunks 2..N wait until `interpolgrid_v3` passes an exact-size plus trailing-marker check | EXACT (scheduling) | Prevents concurrent grid builds. Whether the Fortran validates an existing grid against the current potential is for the integration layer (relevant only to directory reuse, #23) |
| 13 | model_iterator.py:1507-1545 | core budget: subtract active NNLS and finalize cores | n/a | Scheduling only |
| 14 | model_iterator.py:1546-1575 | `finally`: terminate chunks, release claims, join pools, wait for deferred compression | EXACT | Not run on SIGKILL, and SIGTERM was the usual way runs ended (dr4grid_bape r1–r3 exit 143). Leftovers verified on disk: #27 |
| 15 | model_iterator.py:1577-1606 | `pool_timings_iter*.json` telemetry | n/a | — |
| 16 | model_iterator.py:1608-1621 | Phase 3 chi2_ext over all `rows_to_do` | EXACT (same as legacy :694-703) | Pre-existing LATENT issue: for a row whose integration failed, `create_and_run_model` (:868-891) calls `get_orblib()`, which can start a full non-pooled integration inside the `ncpus_ext` pool. A missing weight file raises a non-RuntimeError and aborts the iteration. Not triggered: 0 failed rows |
| 17 | model_iterator.py:1626-1667 | `_run_split_after_assign` fallback | EXACT | Copy of the Split flow |
| 18 | config_reader.py:581-633 | new keys `orblib_box_chunks`, `orblib_tube_chunks`, `orblib_box_chunk_weights`, `orblib_workers`, `orblib_mkl_threads` | n/a | Validation and logging only |
| 19 | orblib.py:165-178, 1562-1615 | `is_chunked`; per-family bounds; `orbit_chunk_bounds` delegates to `weighted_chunk_bounds` | EXACT (given chunk invariance) | Uniform split is identical to legacy (unit test 1 in dev_tests/test_pooled_chunking.py). Weighted bounds are contiguous, start at 1 and cover 1..n. Coverage of the qgrid stream is enforced at merge (orblib_chunks.py:196-215) |
| 20 | orblib_chunks.py:441-596 | `BOX_ENERGY_GRADED` / `MILD` profiles, `_resolve_orbit_weights`, `weighted_chunk_bounds`, `chunk_costs` | EXACT (scheduling only) | Only moves chunk boundaries. Chunk boundaries matter to results only through #24 |
| 21 | orblib.py:930-965 | `create_fortran_input_orblib(family_bounds=…)` | EXACT | The .in files differ only in start/number and output names (checked by diffing orblib.in against a chunk .in) |
| 22 | orblib.py:1159-1250 | `prepare_chunked_build`: md5-validated reuse, claim, ICs reused only if `ics_match_settings`, markers removed | EXACT | — |
| 23 | orblib.py:1253-1352 | `finalize_chunked_build`: log concat, per-family merge in 2 threads, atomic `os.replace` of plain .dat (deferred) or bz2, MGE masses, then `tube_box_done` + md5 | EXACT for production; **LATENT BUG** at :1281-1292 | `_merge_family` **skips merging** whenever merged `{root}_{kind}.dat[.bz2]` already exist, and the new md5 is then stamped (:1338). After an md5 mismatch, :394-425 says "the merge overwrites the stale outputs atomically", which is false: the previous parset's library is kept and relabelled. The same skip is inherited from legacy `get_orbit_library_chunked`. Not triggered: md5 184/184 match |
| 24 | legacy_fortran/orblib_f_new_mirror.f90:105-146 (commit ab3d782; in my scope as RNG-across-chunks) | `random_gauss`: per-call `gaussdev`→`ran1` replaced by a `save`d xoshiro256+ state indexing a 65,536-entry Gaussian pool, filled on the first call | **BUG** (determinism) + APPROX (finite pool) | Measured: chunked ≠ monolithic with LVM psf = 1.0, identical with psf = 0; legacy is identical with psf = 1.0. Two mechanisms. (a) PSF deviates depend on every earlier PSF call in the process. (b) The one-time fill makes 32,768 `gaussdev` calls (about 83k `ran1` draws) on the first PSF-convolved orbit's freshly reseeded `ran1` stream, which shifts that orbit's later `XOUT` phase draws (:841-843). That is why even qgrid and orbclass differ |
| 25 | orblib_chunks.py:164-240 | `merge_files` reworked: framing from a memmap, then streamed 8 MB copy | EXACT | Same byte ranges as legacy (header, then each chunk's [header_end, footer), then the last footer). Measured: psf = 0 merged equals monolithic SHA, and legacy-exe merged equals monolithic SHA. **Minor BUG** at :233: `if not chunk: break` silently writes a short file if a chunk shrinks between framing and copy. It should raise. Only reachable under concurrent modification |
| 26 | orblib_chunks.py:105 + _fast_orblib.c:83-97 | C `count_records` | EXACT | Same accept/reject rules as Python (marker mismatch, record past end, short tail all give -1, which raises ValueError) |
| 27 | orblib_chunks.py:399-428 | merge all kinds plus orbclass concurrently (2 threads), then remove chunks | EXACT | Independent outputs. Disk check: orblib_006_006..011 still hold 37 GB of chunk files from the SIGTERM'd attempts (pids 581157, 655367); orblib_006_000..005 hold 106 GB of uncompressed libraries whose deferred compression was killed |
| 28 | orblib.py:333-375 | `compress_deferred_files` (bzip2 to tmp, then mv, then rm) | EXACT | Lossless and atomic. Runs only after every row of the library is solved (model_iterator.py:1384-1395) and is joined before Phase 3 |
| 29 | orblib.py:1893-1907 | the decompress step symlinks to the plain .dat when present | EXACT | Same bytes. No reader runs concurrently with that library's compression (#28) |
| 30 | orblib.py:1954-1965, 2340-2375 | in-RAM `_held_walks` cache; the PM walk `.npz` is no longer persisted when the C path exists | EXACT | Same arrays. The cache key includes path, norb and n_ap |
| 31 | orblib.py:2140-2160, 2237-2240, 2317-2364; orblib.py:2700 | C `walk_losvd_records_file`, `walk_pm_records_file`, `read_qgrid_density` (16 MB `read()`), MADV_SEQUENTIAL | EXACT (losvd measured); pm and qgrid pending T5 | T5 on production `orblib_006_000/datfil/orblib_losvd_hist.dat` (307 MiB, about 19 buffers, 4,365,000 pairs): start, ivmin and nv are bit-equal to the Python reference walker. pm_hist (5.4 GB) and qgrid (1.9 GB) did not fit in 3 min, so they are scripted below. Note that `walk_losvd_records_file` is defined twice in _fast_orblib.py; the later definition wins |
| 32 | orblib.py:2383-2425 | `scatter_pm_hist` C path, plus vectorised Python fallback for `keep` | EXACT (claimed) | The fallback reorders batches but only does scatter-add of unique (orbit, aperture) slots. Not re-measured |
| 33 | orblib.py:2609-2617 | qgrid presence accepts plain .dat | EXACT | — |
| 34 | orblib.py:2676-2725 | `size_ql<16` guard for intrinsic moments; C `read_qgrid_density`; skip `.dens.npz` cache when plain exists | EXACT (density), information loss (moments) | See #35 |
| 35 | orblib_f_new_mirror.f90:2636-2686, 2818-2960 (commit 1d60e41) + model_iterator.py:1103-1105 | `qgrid_light_only`: allocate `n_ql = 1`, accumulate only the count | **EXACT** for density; drops moments 1–15 | Old `qgrid_store` (6aa90a7 :2607-2643) adds 1 for the unique mirror with x>0, y≥0, z>0 (2 when y = 0). The new light branch adds 1, or 2 when py = 0, at the same `hunt` indices from the same |x|, |y|, |z| expressions. Integer-valued sums, same `norm`. Old-vs-new full-mode equivalence rests on that code reading. Light-only vs full mode on the same turbo exe is **measured** bit-identical (T2), which is the test that matters for χ²/mass information |
| 36 | model.py:317-349 | `update_orblib_flags` accepts plain `.dat` as well as `.bz2` | EXACT for the pooled path; LATENT for the unchunked path | It is called for **every** directory at every `Configuration` load (config_reader.py:671-675), i.e. once per active-GP batch, and **creates** `tube_box_done` from file presence. In the pooled path plain files appear only by `os.replace` of a complete merge, so this is safe. In the unchunked Fortran path the plain stream files are written progressively, so a killed run plus stale mass_*.ecsv (rebuild in place) would be flagged done. Also, a pooled run killed after `os.replace` + MGE masses but before `tube_box_done` gets a marker with no md5 ("trust once"). Its row is then not stranded, is never solved (the driver never calls `reattempt_failed_weights`), and `load_completed` silently drops it. Not triggered: 184/184 all_done |
| 37 | model.py:789-794 (unchanged) | `AllModels.save` is a non-atomic `table.write(overwrite=True)` | pre-existing, more exposed | The pooled iterator saves after every solve and every finalize (tens of times per iteration), and runs were routinely SIGTERM'd. A kill mid-write would truncate the table. Not observed |
| 38 | orblib.py:480-551 (unchanged) | pid-only build lock | pre-existing | Across nodes on shared GPFS, a stale lock's pid can match a live local process (endless `wait_for_orblib_build`), or a live remote holder can look dead. No `building.lock` left on disk (0/184) |
| 39 | dev_tests/test_pooled_chunking.py | unit + e2e SHA test (NGC6278) | n/a | The e2e test predates the `random_gauss` change and ran on a galaxy/config whose PSF I did not check. It cannot vouch for the turbo exe |
| 40 | TURBO_NOTES.md, .gitignore, Makefile | docs/build (`-ftree-loop-linear` → `-flto`) | n/a | Build flags belong to the integration layer |

## Error budgets

- **#24, PSF RNG (chunk-layout dependence).**
  - This is not a bias: each layout gives an equally valid random realisation of (i) the LVM PSF offsets of every orbit, and (ii) the sampling-phase draws of the first PSF-convolved orbit of each process. Item (ii) covers 28 chunks, i.e. at most 28 of 30,000 orbit bundles, or 0.09%.
  - The size of the effect on χ² is **not measured**. For scale only:
    - Gemini's own seed-change ablation (audit_20261215/panel/AUDITOR_C, a claim, not checked) reports Δkinchi2 = +1,868 when every phase draw changes;
    - the run12 summary quotes legacy realisation jitter of ±1,302.
  - Mechanism (a) redraws every LVM PSF offset of every orbit, so I have **no basis for a bound** below a full seed change. Test T4 measures it directly.
  - Consequences:
    - turbo-vs-legacy differences mix code changes with this extra realisation noise;
    - turbo results are reproducible only with identical chunk counts and weights. Production used 16/12 mild_graded for all 132 models, so the turbo models are mutually consistent.
- **#24, finite Gaussian pool.**
  - The PSF kernel is the empirical distribution of 65,536 Box–Muller deviates, fixed per process.
  - Sample σ error ≈ 1/√(2N) = 0.28% rms. Sample mean offset ≈ 1/√N = 0.004 σ, i.e. 0.004" for the 1" LVM PSF.
  - LVM apertures are tens of arcsec, so this is negligible (≪ 10⁻³ of aperture mass).
  - The index pairs use xoshiro256+ bits 16–31 and 32–47 (:141-142). I did not test their independence.
- **#35, qgrid_light_only.** Zero error in the density. There is no error budget because nothing approximated is used. The cost is lost information (moments).
- I found no other APPROXIMATION in this layer.

## Tests prepared

Scripts are in `W/audit_turbo/pipeline/`. Python is `/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python`. ROOT is `W/dynamite-turbo`. The turbo exe is `W/dynamite-turbo/legacy_fortran/orblib_new_mirror`. The legacy exe is `/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran/orblib_new_mirror`. M16 is `W/dr4std/grid/NGC5139_output/models/orblib_016_011` and M3 is `…/orblib_003_000`. All scripts read production only (they copy inputs) and write only under their WORK_DIR.

**Already run (single core, node-10):**

- **T0 `check_bookkeeping.py`** (about 100 s).
  - Result: `bookkeeping_result.json`. The summary is in the verdict above.
- **T1-probe `rng_chunk_test.py`** (110 s turbo, 141 s legacy).
  - Turbo: M16, tube orbits 7501–7502, K = 2.
    - psf1: qgrid, losvd_hist, pm_hist and orbclass all differ. pm_hist is even a different size: 73,577 vs 73,569 bytes.
    - psf0: all identical.
  - Legacy: M3, same orbits, K = 2. psf1 and psf0 all identical.
  - Output is in `probe.out` and `probe_legacy.out`. I deleted the probe work dirs afterwards; the scripts rebuild them.
- **T2-probe `qgrid_light_test.py`** (64 s). M16, orbits 7501–7502, production psf.
  - size_ql 16 vs 1. Density is bit-identical for both orbits (max |Δ| = 0).
  - losvd_hist and pm_hist are identical.
  - Output is in `ql_probe.out`.
- **T5-probe `t5_stream_readers.py losvd`** (34 s): bit-equal, as reported in #31.
- **`cmp_backups.py`, `cmp2.py`**: backup-table diffs and weight-file mtimes (verdict item 4).
- **grep of all 368 production family logs for failed orbits**: counts are in `failed_orbits_iter0-5.txt` and `failed_orbits_iter6-16.txt`.

**To launch (main session):**

- **T1-full: chunk invariance at scale, both families, legacy control.** 1 core, < 2 GB RAM, about 1 GB disk.
  - Expected wall time: turbo about 10–15 min per family; legacy about 25–40 min.
  - Expected result: turbo psf1 differs and psf0 is identical; legacy is identical in both.
  ```
  /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/launch.sh audit_pipe_t1 "cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline && P=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python && \$P rng_chunk_test.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models/orblib_016_011 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline/t1_turbo /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo/legacy_fortran/orblib_new_mirror /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo 7001 24 6 orblib && \$P rng_chunk_test.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models/orblib_016_011 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline/t1_turbo /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo/legacy_fortran/orblib_new_mirror /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo 7001 24 6 orblibbox && \$P rng_chunk_test.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models/orblib_003_000 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline/t1_legacy /nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran/orblib_new_mirror /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo 7001 24 6 orblib"
  ```
- **T2-full: light-only exactness on more orbits.** 1 core, about 5 min.
  - Expected result: density bit-identical.
  ```
  /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/launch.sh audit_pipe_t2 "cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python qgrid_light_test.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models/orblib_016_011 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline/t2 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo/legacy_fortran/orblib_new_mirror 7001 24 orblib && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python qgrid_light_test.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models/orblib_016_011 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline/t2box /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo/legacy_fortran/orblib_new_mirror 7001 24 orblibbox"
  ```
- **T3: IC determinism against thread count.** Up to 8 cores, < 8 GB.
  - Runtime: unknown, probably 5–20 min. The agama potential setup alone took more than 90 s single-threaded in my aborted probe.
  - Pass condition: `all_thread_counts_identical` is true, and `*_eq_production` is true. Production ICs were made in an 8-worker pool with `OMP_NUM_THREADS = 8` set in the parent. The parent had 16 from the driver and libgomp may already have been initialised, so the effective count could be 8 or 16; hence 16 is included. T4 builds its ICs in the parent with 16 threads, because a single model never uses the pool.
  ```
  /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/launch.sh audit_pipe_t3 "cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python ic_determinism_test.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models/orblib_016_011 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline/t3 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/config_turbo_v3.yaml /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo 1 8 16"
  ```
- **T5: streaming readers against the Python reference on production files (pm_hist and qgrid).** 1 core, about 12 GB RAM (the pm walker holds Python lists of about 10⁷ ints; qgrid holds two 1.9 GB density arrays).
  - Wall time: about 10–30 min.
  - Pass condition: `ALL BIT-EQUAL True` on all four lines. The losvd line has already passed.
  ```
  /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/launch.sh audit_pipe_t5 "cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline && for k in qgrid pm; do for r in orblib orblibbox; do /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python t5_stream_readers.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models/orblib_006_000/datfil /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo \$k \$r || exit 1; done; done"
  ```
- **T4: end-to-end reproduction of one production model, and its chunk-layout sensitivity.** This is the decisive one for science.
  - Source row: best kinchi2 among iterations ≥ 6, rebuilt in fresh directories with the production config. Runs:
    - A = production layout 16/12 mild_graded;
    - A2 = A repeated;
    - B = 24/4 energy_graded, the iterations 2–5 layout.
  - What the comparisons settle:
    - A vs production (SHA per stream, begin.dat, kinchi2) tests full reproducibility, including IC thread-determinism. A ≠ production is expected only if T3 fails.
    - A vs A2 must be bit-identical.
    - B − A in kinchi2 **is the error budget of #24**.
  - Footprint per run:
    - 32 cores (total_cores = 32, one NNLS at 16 MKL threads);
    - peak RAM about 75 GB during NNLS (one solve; config comment measured 60–73 GB per solve at this size);
    - disk about 19 GB uncompressed, then bz2;
    - wall time about 40–60 min integration plus about 10–15 min NNLS.
  - Run the three in sequence (about 3–4 h), or on separate nodes. The compare step needs 1–4 cores for about 20 min (it decompresses 6 production streams).
  ```
  /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/launch.sh audit_pipe_t4 "cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline && export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/pocomc_pkgs:/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-turbo && C=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/config_turbo_v3.yaml && T=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/all_models.ecsv && O=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/pipeline/t4 && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python t4_layout_run.py \$C \$T \$O A 16 12 mild_graded && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python t4_layout_run.py \$C \$T \$O A2 16 12 mild_graded && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python t4_layout_run.py \$C \$T \$O B 24 4 energy_graded && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python t4_compare.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output \$O/A \$O/A2 \$O/B"
  ```
  - Caveat: the dynamite_analysis escape modules must be importable. The production driver used the same PYTHONPATH, so they should be. A PSF = 0 variant needs a modified input pack and is not scripted. Run it only if the user wants the "PSF = 0" rule applied to the next grid.

## Findings ranked by severity

1. **(High: correctness of a claim, reproducibility; science impact unmeasured)** The production turbo libraries (iterations 6–16) are **not** what the "bit-identical chunked = monolithic" claims say.
   - Cause: the turbo `random_gauss` (orblib_f_new_mirror.f90:105-146) escapes per-orbit seeding whenever any PSF is non-zero, and the LVM PSF is 1.0".
   - Evidence: measured in T1-probe; the legacy exe is invariant.
   - Fix (Fortran, about 5 lines): reseed the xoshiro state, and either refill or offset the pool, from the per-orbit seed in the `first` block at :402-429. Or revert `random_gauss` to `gaussdev`. Either fix also removes the pool-fill perturbation of the first orbit's phase draws.
   - Until fixed, any turbo-vs-legacy or layout-vs-layout comparison carries extra realisation noise.
   - Also tell the integration-layer auditor, because this is Fortran.
2. **(High: user decision)** LVM PSF = 1.0" in the production pack, against the recorded rule "HST and LVM PSF = 0".
3. **(Medium: lost information)** 132/184 libraries are `qgrid_light_only`, so no intrinsic velocity moments or anisotropy products exist for any turbo model. A re-integration costs about 8 CPU-h per model.
4. **(Medium: latent, and its trigger did occur)** Reusing a directory for a different parameter set is not safe. Three code paths each fail open:
   - stale ICs are reused, because the fingerprint ignores the potential (start_grid.py:61-66; model_iterator.py:1222-1225; orblib.py:1200-1216);
   - stale merged streams are kept and stamped with the new md5 (orblib.py:1281-1292, contrary to the docstring at :400);
   - an existing `interpolgrid_v3` is presumably reused (not checked; integration layer).

   The trigger happened: the turbo run reused `orblib_006_000…009` for new parameters after the legacy round-6 rows were dropped. It was defused only by what looks like a manual wipe. The md5 file cannot detect this case. Fix: include a potential hash in the IC sidecar, and make finalize refuse, or delete, merged outputs whose md5 does not match before integrating.
5. **(Low: latent)** Rows with a library but no weights are never re-solved in the active-GP flow, and are silently dropped (#36). Not triggered.
6. **(Low)** `merge_files` silent short copy (orblib_chunks.py:233). It should raise.
7. **(Low, pre-existing, more exposed)** non-atomic `AllModels.save`; pid-only cross-node lock; Phase 3 can integrate inside the ext pool for failed rows.
8. **(Low: driver)** active_gp_inference r4 died at config_reader.py:671. The driver's appended rows had a non-string `directory` value, so `path + d` failed. The driver was edited at 12:43 and r5 started at 12:44. The backup diffs and md5 checks show no surviving row was altered. Unexplained: `orblib_006_007/datfil/start_grid.json` was rewritten at 12-14 13:37, after that library finished (10:11), while its `begin.dat` is unchanged from 07:31. Probably a Gemini audit script; it does not affect the library.
9. **(Housekeeping)** 106 GB uncompressed (orblib_006_000..005) plus 37 GB orphan chunks (orblib_006_006..011) on GPFS; duplicate IC-worker .in files; `fort.30` (pre-existing, unused).
10. **(Resolved)** chi2_ext: both legacy bugs are fixed, and B2 is settled from data. No row of the 184 has a doubled χ². The legacy whole-column bug was numerically harmless here because ext ≡ 0.

## What I could not establish

- The kinchi2 impact of finding 1 (T4 measures it). I also did not check whether production PSF = 1.0 for LVM was intended.
- IC determinism against OpenMP thread count (T3).
- Whether `interpolgrid_v3` is validated against the current potential when it already exists in a reused directory (integration layer). It matters only in the directory-reuse path, which production did not hit.
- Bit-exactness of the C record walkers and `scatter_pm_hist` (#31, #32). I only read the Python side. Gemini claims 0.00e+00 against mmap.
- The fcecd2f "SHA-256 identical to Split" claim on NGC6278 (I did not rerun it). My legacy-exe control (T1-probe) supports chunk invariance for the old Fortran on ω Cen inputs, for 2 orbits only.
- Whether thread count in the NNLS workers changes results (NNLS layer).
- Which solver code (6aa90a7 vs fcecd2f) produced the weight files of iterations 0–1 versus 2–5. I infer it from launch scripts and timestamps only; turbo code is excluded by mtime.
- Build provenance is inferred, not hash-verified. On the node, `orblib_new_mirror` was built 12-13 12:55:07 and `libfast_orblib.so` 12:54:03. Every source file's mtime is earlier, and the tree is clean at e7596e8. The last commit touching those sources (5c684c2) is timestamped 12:57:49, i.e. committed after the build. The T1 and T2 measurements used the real binaries, so they hold either way.
