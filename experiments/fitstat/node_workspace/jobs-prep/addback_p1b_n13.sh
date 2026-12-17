#!/usr/bin/env bash
set -euo pipefail
source /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/env.sh
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/dr4_gc/venv/bin/python
$PY -u "$W/addback_ell/run_dr4_cf_vs_agis_diag.py"
