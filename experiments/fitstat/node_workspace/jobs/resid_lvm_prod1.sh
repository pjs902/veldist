export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PFIG_MODEL=orblib_001_001/ml02.96:529691.4610111952
export PFIG_WEIGHTS=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/prod_orblib_001_001_ml02.96.npz:w_new
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/paperfig && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u extract_resid.py --sets veldist lvm
