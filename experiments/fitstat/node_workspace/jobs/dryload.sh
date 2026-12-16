export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-fitstat MKL_NUM_THREADS=1
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/dryload.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/config.yaml 2>&1 | grep -v INFO
