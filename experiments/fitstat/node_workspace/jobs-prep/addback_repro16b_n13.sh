#!/usr/bin/env bash
set -euo pipefail
source /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/env.sh
export PYTHONPATH="$W/pylib:$W/veldist/src"
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
$PY -u "$W/addback_ell/rebuild_hst_veldist.py" \
  --mode old \
  --addback-fits "$W/addback_ell/data/rotation_corrected_proper_motions.fits" \
  --out-dir "$W/addback_ell/out/repro16" \
  --n-jobs 8 \
  --subset-bins 16
