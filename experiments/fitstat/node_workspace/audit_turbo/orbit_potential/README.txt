AUDIT of the DYNAMITE speed-up, orbit-integration and potential layer (2026-12-16)
Report: /Users/pesmith/research/veldist/docs/handover-2026-12-16/10-turbo-audit-orbit-potential.md (laptop)
D=$W/audit_turbo/orbit_potential     W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
Nothing here touches production directories: inputs are read from the model dir, all outputs go under $D.

ALREADY DONE (by the auditor, 2026-12-16, node-10):
  bash $D/build.sh   -> build_legacy/, build_turbo/ (patched orblib_new_mirror + probe_force). BUILD_OK.
     Legacy Makefile flag -ftree-loop-linear is a hard error on GCC 11.5 without isl; build.sh drops it (FLAGS file).
  T2 production half: t2/turbo/probe.out (78 s). The legacy half is not run (its 640x64x64 table takes > 3 min).

T2  force probe, legacy vs production, best grid model orblib_012_002      [1 core, < 1 GB, ~5-8 min]
  $W/launch.sh audit_t2 "bash $D/run_t2.sh"
  -> t2/summary.txt  (max err_tot / err_star per radius band, symmetry planes, path-work error)
  Builds t2/legacy/interpolgrid and t2/turbo/interpolgrid_v3, which T1 needs.

T1  phase-locked per-orbit A/B (needs T2 first)                          [32 cores, ~5 GB, ~20-40 min]
  $W/launch.sh audit_t1 "bash $D/run_t1.sh 32"
  64 single-core runs: {legacy,turbo} x phase shift {0.0,0.5} x {tube,box} x 8 energy shells (1,3,6,10,15,20,25,30),
  20 bundles (x27 dithers) each, PSF sigma set to 0, sampling phase locked to the dithered-orbit index
  (patch_audit.py), every accepted integration logs ' AUDIT_E orbit rtol dE/E'.
  -> t1/summary.txt, t1/summary.json.  Reading:
     code/phase ~ <= 1 everywhere: the integration change is indistinguishable from re-sampling phases (PASS).
     code/phase >> 1 in some shell, or coherent-bias code/phase >> 1: a systematic per-orbit change (FINDING).
     |dE/E| distributions per code: the per-orbit energy conservation question.
  Smoke-tested (production code, 2 bundles, shell 15): runs, parses, L1(self)=0.
  CAVEAT: a 1e-6 relative perturbation already decorrelates chaotic orbits completely (fix_interp m06_ml_only: +4.0k),
  so box shells give code/phase ~ 1 BY CONSTRUCTION. Discriminating: coherent-bias ratio and the tube shells.
  T1 is a per-orbit sanity check; the kinchi2 question is T3's.

T3  (RUN FIRST) full-pipeline seed replicas (the only way to get the kinchi2 realisation scatter in the dr4grid setup)
  Uses Gemini's own drivers in $W/dr4std/inv/fix_interp (read them first; they rebuild one model from
  dr4std/grid all_models at --perturb 0, i.e. identical ICs, only the sampling-phase seed changes).
  Legacy needs PYTHONPATH=$W/dynamite-pool (the R2-R5 reference Python) + escape-feasibility Fortran (set in script).
  Each job: legacy ~20-45 CPU-h orbit integration (~1-1.5 h on 32 cores), production ~8 CPU-h (~20 min on 32 cores);
  one NNLS solve ~15 min, ~60-75 GB RAM.  Run at most 2 at once on a node with >= 160 GB free.
    PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python; F=$W/dr4std/inv/fix_interp; E="OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0"
    # best model, legacy x3 seeds, production x2 more seeds (seed 4242 production = the grid entry itself)
    $W/launch.sh t3_best_leg4242 "env $E PYTHONPATH=$W/dynamite-pool  $PY -u $F/run_one_legacy.py --out-dir $D/t3/best_leg4242 --dir-prefix orblib_012_002/ --seed 4242 --perturb 0 --cores 32"
    $W/launch.sh t3_best_leg4243 "env $E PYTHONPATH=$W/dynamite-pool  $PY -u $F/run_one_legacy.py --out-dir $D/t3/best_leg4243 --dir-prefix orblib_012_002/ --seed 4243 --perturb 0 --cores 32"
    $W/launch.sh t3_best_leg4244 "env $E PYTHONPATH=$W/dynamite-pool  $PY -u $F/run_one_legacy.py --out-dir $D/t3/best_leg4244 --dir-prefix orblib_012_002/ --seed 4244 --perturb 0 --cores 32"
    $W/launch.sh t3_best_v4243   "env $E PYTHONPATH=$W/dynamite-turbo $PY -u $F/run_one_v3.py     --out-dir $D/t3/best_v4243   --dir-prefix orblib_012_002/ --seed 4243 --perturb 0 --cores 32"
    $W/launch.sh t3_best_v4244   "env $E PYTHONPATH=$W/dynamite-turbo $PY -u $F/run_one_v3.py     --out-dir $D/t3/best_v4244   --dir-prefix orblib_012_002/ --seed 4244 --perturb 0 --cores 32"
    # m06 (orblib_002_002): legacy third seed (4242 = dr4grid entry, 4243 = fix_interp/m06_legacy_rep1 with ml*(1+1e-6))
    $W/launch.sh t3_m06_leg4243  "env $E PYTHONPATH=$W/dynamite-pool  $PY -u $F/run_one_legacy.py --out-dir $D/t3/m06_leg4243  --dir-prefix orblib_002_002/ --seed 4243 --perturb 0 --cores 32"
    # determinism control: must reproduce the grid kinchi2 553257.75 to NNLS round-off (same 16/12 mild_graded layout)
    $W/launch.sh t3_best_v4242   "env $E PYTHONPATH=$W/dynamite-turbo $PY -u $F/run_one_v3.py     --out-dir $D/t3/best_v4242   --dir-prefix orblib_012_002/ --seed 4242 --perturb 0 --cores 32"
    $W/launch.sh t3_m06_leg4244  "env $E PYTHONPATH=$W/dynamite-pool  $PY -u $F/run_one_legacy.py --out-dir $D/t3/m06_leg4244  --dir-prefix orblib_002_002/ --seed 4244 --perturb 0 --cores 32"
  Each prints "chi2=... kinchi2=... | vs dr4grid: d_kin=...". Compare the within-code SD with the between-code mean difference.
  Caveat: run_one_*.py differ from production in chunk counts (legacy 36/12 energy_graded, v3 16/12 mild_graded);
  legacy results are chunk-invariant (per-orbit reseed by global index); production LVM PSF draws are not (pool), so
  the v3 replicas are also LVM-PSF realisations, which is what we want.
