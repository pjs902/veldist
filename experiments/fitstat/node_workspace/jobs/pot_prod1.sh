export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PFIG_MODEL=orblib_001_001/ml02.96:529691.4610111952
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/paperfig && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u extract_potential.py
