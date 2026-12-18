#!/usr/bin/env bash
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
source "$W/env.sh"
exec /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python "$W/dprkn8_val/run_batch1_driver.py"
