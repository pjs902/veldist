#!/bin/bash
# Variant (a): DR4 refit + D67 inner sigma floor 2", outer six frozen at the adopted DR4 values. NOT launched.
# All outputs under /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge/products/dr4_floor2 (+ products/final/ created empty by run_final's import). Nothing in numdens is touched.
set -e
T=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/numdens_mge
export MGE_GAIA_DIR=$T/products/dr4_inputs_infl MGE_S8_KSIG=0.0075 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $T/scripts
nice -n 19 /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -W ignore run_final.py --fit 0 --fit-geyer-all --nstart 24 --sigma-min-inner 2.0 --inner-only --frozen $T/products/mge_direct_refit_sol.npy --outdir dr4_floor2 --tag dr4_floor2 2>&1 | tee /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/dr4_floor2.log
nice -n 19 /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -W ignore /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/post_a.py 2>&1 | tee /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/mge/dr4_floor2_post.log
