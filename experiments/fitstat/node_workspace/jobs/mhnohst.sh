export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-losonly
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/holdout
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/model_hists.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/v4priv/config.yaml orblib_001_001/ml02.96 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/holdout/model_hists_nohst_001_001.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/holdout/nohst_001_001_ml02.96.npz:w_los /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/prod_orblib_001_001_ml02.96.npz:w_new
