#!/bin/bash
# DR4 Gaia + DR4 MGE gold single model (dr4mge). NOT launched by whoever wrote it; launch from the main session:
#   tmux new-window -d -t veldist-fitstat -n dr4mge_ml "bash /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/jobs/dr4mge_ml.sh"
# Self-logging (same contract as launch.sh/run_job.sh): log -> $W/logs/dr4mge_ml.log, exit status -> .exit.
# Library = gprun's: dynamite-6aa90a7 (has pm_laplace_rowspace_kappa / working_set; dynamite-fitstat HEAD does not).
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
mkdir -p "$W/logs"
LOG=$W/logs/dr4mge_ml.log
[ -e "$LOG" ] && { echo "log $LOG exists: pick a new name or move it" >&2; exit 3; }
source "$W/env.sh"
{
  echo "[$(date +%FT%T)] start dr4mge_ml on $(hostname)"
  echo "free: $(free -g | awk '/Mem:/{print $7" GB available"}'), load: $(cut -d' ' -f1-3 /proc/loadavg)"
  cd "$W/dr4mge_ml" || { echo "cd failed"; echo 1 > "$W/logs/dr4mge_ml.exit"; exit 1; }
  # 1 solve x 16 MKL threads (as gprun); integration: 1 library x 24 chunks x 2 families = 48 procs (config)
  export MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 PYTHONPATH=$W/dynamite-6aa90a7
  nice -n 19 "$W/../ENV_mkl/bin/python" -u "$W/dr4mge_ml/run_ml.py" "$W/dr4mge_ml/config.yaml"
  rc=$?
  echo "[$(date +%FT%T)] exit $rc"
  echo $rc > "$W/logs/dr4mge_ml.exit"
} 2>&1 | tee -a "$LOG"
# tee swallows the pipeline status; the .exit file is the authority
