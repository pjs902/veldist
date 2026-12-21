#!/usr/bin/env bash
# Reproduce the IMBH detection-path forecast (doc 08). Already run 2026-12-21 on astro-node-12 (stage by stage);
# this script redoes everything: <= 10 threads, < 4 GB total, ~6 min wall.
#   printf '%s\n' "bash $W/dr4std/imbh_diag/forecast/run_forecast.sh" | ssh astro-node-1X "$W/launch.sh imbh_forecast"
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
cd "$W/dr4std/imbh_diag/forecast"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
[ -f stars.npz ] || nice -n 19 $PY -W ignore prep_stars.py
nice -n 19 $PY -W ignore forecast.py truth > log_truth.txt 2>&1
for o in i_prod_apertures_hq ii_rings150_hq iii_rings150_qa iv_rings150_RT_qa iv_star_RT_qa; do
  nice -n 19 $PY -W ignore forecast.py bulk $o > log_bulk_$o.txt 2>&1 &
done
wait
nice -n 19 $PY -W ignore forecast.py df 13.0 > log_df13.txt 2>&1 &
nice -n 19 $PY -W ignore forecast.py df 1.0 > log_df1.txt 2>&1 &
wait
nice -n 19 $PY -W ignore forecast.py acc > log_acc.txt 2>&1
ls -la fc_*.json
