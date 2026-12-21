#!/usr/bin/env bash
# Doc 20: equipartition measurement + figures. Single process, 1 core, peak < 10 GB (astrometry.fits ~1.5M rows).
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
source "$W/env.sh"
cd "$D/equipartition"
export PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$D/t3_pack_nomember:$D/core_tail:$D/hybrid"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -u -W ignore measure_equipartition.py --self-test
"$PY" -u -W ignore measure_equipartition.py
MATPLOTLIBRC="$D/equipartition/matplotlibrc" "$PY" -u plot_equipartition.py "$D/equipartition/figs"
echo "=== RUN_EQUIPARTITION COMPLETE ==="
