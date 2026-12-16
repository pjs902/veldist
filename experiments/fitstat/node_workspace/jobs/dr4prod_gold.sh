#!/bin/bash
# DR4-Gaia gold-standard single model (dr4prod). NOT launched by whoever wrote it; launch from the main session:
#   tmux new-window -d -t veldist-fitstat -n dr4prod_gold "bash /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/jobs/dr4prod_gold.sh"
# Self-logging (same contract as launch.sh/run_job.sh): log -> $W/logs/dr4prod_gold.log, exit status -> .exit.
# Library = gprun's: dynamite-6aa90a7 (has pm_laplace_rowspace_kappa / working_set; dynamite-fitstat HEAD does not).
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
mkdir -p "$W/logs"
LOG=$W/logs/dr4prod_gold.log
[ -e "$LOG" ] && { echo "log $LOG exists: pick a new name or move it" >&2; exit 3; }
source "$W/env.sh"
{
  echo "[$(date +%FT%T)] start dr4prod_gold on $(hostname)"
  echo "free: $(free -g | awk '/Mem:/{print $7" GB available"}'), load: $(cut -d' ' -f1-3 /proc/loadavg)"
  cd "$W/dr4prod" || { echo "cd failed"; echo 1 > "$W/logs/dr4prod_gold.exit"; exit 1; }
  # 1 solve x 16 MKL threads (as gprun); integration: 1 library x 24 chunks x 2 families = 48 procs (config)
  export MKL_NUM_THREADS=16 OMP_NUM_THREADS=16 PYTHONPATH=$W/dynamite-6aa90a7
  nice -n 19 "$W/../ENV_mkl/bin/python" -u "$W/dr4prod/run_one.py" "$W/dr4prod/config.yaml"
  rc=$?
  echo "[$(date +%FT%T)] exit $rc"
  echo $rc > "$W/logs/dr4prod_gold.exit"
} 2>&1 | tee -a "$LOG"
# tee swallows the pipeline status; the .exit file is the authority
