#!/usr/bin/env bash
# T1 driver. Usage: run_t1.sh [NPAR]  (default 32 parallel single-core processes)
set -euo pipefail
D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential
NPAR=${1:-32}
python3 $D/setup_t1.py
xargs -P "$NPAR" -I CMD bash -c CMD < $D/t1/commands.txt
echo "exit codes:"; cat $D/t1/*/datfil/exit | sort | uniq -c
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python $D/analyse_t1.py | tee $D/t1/summary.txt
