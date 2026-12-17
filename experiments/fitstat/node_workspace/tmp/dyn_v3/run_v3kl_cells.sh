#!/bin/bash
# feature/production-v3-kl (0de7c1c, export v3kl = v3 + the primal-dual active-set ADMM finish) on the B1 library.
# Run SEQUENTIALLY in one window. 16 threads; per solve ~20-30 min (Gram ~1100 s dominates), peak RSS ~56 GB
# + the polish's |S|^2 float64 block (2-3 GB at |S| 15-20k, 16 GB if |S| -> p = 45000): budget 75 GB.
set -x
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3
# KL lambda=10, certified finish (gap <= 1e-6 chi2); default max_iters 4000 (after 8 failed attempts it is plain ADMM, which does not converge)
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_CBWR=COMPATIBLE MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u test_v3_same_library.py --code-dir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3/v3kl --tag v3kl_kl10_polish --unset ridge_lambda --set ridge_mode=pearson_kl_mrad --set ridge_kl_lambda=10 --set admm_polish_gap=1e-6
# same at rho=0.3 (synthetics: often fewer iterations/rounds; rho does not change the optimum)
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_CBWR=COMPATIBLE MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u test_v3_same_library.py --code-dir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3/v3kl --tag v3kl_kl10_polish_rho03 --unset ridge_lambda --set ridge_mode=pearson_kl_mrad --set ridge_kl_lambda=10 --set admm_polish_gap=1e-6 --set admm_max_iters=20000 --set admm_rho=0.3
# production ridge 0.03 + polish: regression against v3_r1_polish (expect ~170 it, max|dw| ~1e-13)
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_CBWR=COMPATIBLE MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u test_v3_same_library.py --code-dir /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/tmp/dyn_v3/v3kl --tag v3kl_r1_polish --set admm_polish_gap=1e-6
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python compare_v3.py v3kl_kl10_polish v3kl_kl10_polish_rho03 v3_kl10_plain v3_kl10_polish
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python compare_v3.py v3_r1_polish v3kl_r1_polish
grep -h "ADMM done" runs/v3kl_*/dynamite*
# Option B alpha=0: all infil files vs base (single core, a few minutes); exit 1 on any difference
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python seg_byte_check.py seg_byte_check2
