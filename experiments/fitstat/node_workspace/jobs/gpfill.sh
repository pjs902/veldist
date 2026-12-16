set -euo pipefail
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun
sed -e 's/^    total_cores: 48$/    total_cores: 52/' -e 's/^    ncpus: 12  #/    ncpus: 13  # stage 3: 12 profile + gold standard;/' config.yaml > config_stage3.yaml
test "$(diff config.yaml config_stage3.yaml | grep -c '^>')" = 2
grep -n "total_cores: 52\|ncpus: 13" config_stage3.yaml
test "$(grep -c . profile_fill.ecsv)" -gt 13
MKL_NUM_THREADS=16 PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/gp_run.py config_stage3.yaml --profile-fill profile_fill.ecsv
