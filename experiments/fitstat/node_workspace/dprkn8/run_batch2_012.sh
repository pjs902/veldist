#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"
exec /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python \
    "$W/dprkn8_val/run_batch2_driver.py" --model 012_002 --seeds 4242 4243 4244 --cores 28
