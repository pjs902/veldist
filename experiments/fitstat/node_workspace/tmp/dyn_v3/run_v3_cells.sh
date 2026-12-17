#!/bin/bash
# feature/production-v3 node cells, run SEQUENTIALLY (one window: timings share the node load).
# base = feature/turbo-fixes 8b5a928, v3 = feature/production-v3 (exports in /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3).
# 16 threads, about 25 min per cell (B1: 1489 s); peak RSS about the B1 run's, +14 GB (R2 buffer) -11 GB (R1) for v3.
set -x
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_CBWR=COMPATIBLE MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u test_v3_same_library.py --code-dir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3/base --tag base_r1 
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_CBWR=COMPATIBLE MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u test_v3_same_library.py --code-dir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3/base --tag base_r1b 
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_CBWR=COMPATIBLE MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u test_v3_same_library.py --code-dir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3/v3 --tag v3_r1 
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_CBWR=COMPATIBLE MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u test_v3_same_library.py --code-dir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3/v3 --tag v3_r1_polish --set admm_polish_gap=1e-6
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python compare_v3.py base_r1 base_r1b v3_r1 v3_r1_polish
# KL regime (grid v3): the certificate is the arbiter; plain ADMM may not converge (cap raised to 20000)
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_CBWR=COMPATIBLE MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u test_v3_same_library.py --code-dir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3/v3 --tag v3_kl10_polish --unset ridge_lambda --set ridge_mode=pearson_kl_mrad --set ridge_kl_lambda=10 --set admm_polish_gap=1e-6
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_CBWR=COMPATIBLE MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u test_v3_same_library.py --code-dir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3/v3 --tag v3_kl10_plain --unset ridge_lambda --set ridge_mode=pearson_kl_mrad --set ridge_kl_lambda=10 --set admm_max_iters=20000
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python compare_v3.py v3_kl10_plain v3_kl10_polish
# Option B at alpha=0 on the production system: parameters_pot.in bytes vs base (single core, a few minutes)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python seg_byte_check.py
