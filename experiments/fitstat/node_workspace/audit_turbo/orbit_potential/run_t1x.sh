#!/usr/bin/env bash
# T1x driver. Usage: run_t1x.sh [NPAR]   (default 32). Needs T1 outputs in t1/.
set -euo pipefail
D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/audit_turbo/orbit_potential
NPAR=${1:-32}
bash $D/build_hybrids.sh
python3 $D/setup_t1x.py
xargs -P "$NPAR" -I CMD bash -c CMD < $D/t1/commands_x.txt
echo "exit codes:"; for f in $D/t1/{turbo_a098,legacy_a098,h1,h2}_s0.0_*/datfil/exit; do cat $f; done | sort | uniq -c
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python $D/analyse_pairs.py | tee $D/t1/summary_x.txt
