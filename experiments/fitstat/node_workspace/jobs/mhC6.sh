export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-losonly
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/relprod
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/model_hists.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/v4priv/config.yaml orblib_001_001/ml02.96 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/relprod/model_hists_relC6.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/relprod/relC6_orblib_001_001_ml02.96.npz:weights /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/prod_orblib_001_001_ml02.96.npz:w_new
