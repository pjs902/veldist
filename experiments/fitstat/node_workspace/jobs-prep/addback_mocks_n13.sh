#!/usr/bin/env bash
set -euo pipefail
source /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/env.sh
export ADDBACK_NJOBS=8
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/dr4_gc/venv/bin/python
$PY -u "$W/addback_ell/run_final_fit_mocks_pinwheel.py" --mocks-only
