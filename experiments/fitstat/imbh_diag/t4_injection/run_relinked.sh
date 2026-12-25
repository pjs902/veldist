#!/usr/bin/env bash
# Unified t4_injection runner:
#   run_relinked.sh score LIB:ROW ... [/ LIB:ROW ...]
#   run_relinked.sh trend [plain|likelihood|statistic] LIB:ROW ...
#   run_relinked.sh mockrefit draw|terms|drop|read ...
#   run_relinked.sh fullterms | etacheck ... | enclosed ... | read
#   run_relinked.sh THREADS MODE PACK MODEL
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
source "$W/env.sh"
cd "$W/dr4std/imbh_diag/t4_injection"
export PATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin:$PATH JAX_PLATFORMS=cpu
export PYTHONPATH="$W/veldist/src:$W/pylib:$W/dr4std/pack_v2_scripts:$W/dr4std/imbh_diag/t3_pack_nomember:$PWD:$W/dr4std/imbh_diag/core_tail:$W/dr4std/imbh_diag/equipartition:$W/dr4std/imbh_diag/hybrid"
export DYNAMITE_PM_FLOAT32=1 MKL_ENABLE_INSTRUCTIONS=AVX512_E4 MKL_THREADING_LAYER=GNU
export GOMP_SPINCOUNT=0 OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false KMP_BLOCKTIME=0
unset OMP_PLACES KMP_AFFINITY GOMP_CPU_AFFINITY || true
[ "$1" = read ] && exec "$PY" -W ignore resolve_linked.py read
[ "$1" = etacheck ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore eta_groups.py "${@:2}"; }
[ "$1" = enclosed ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore enclosed.py "${@:2}"; }
[ "$1" = fullterms ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore full_terms.py; }
[ "$1" = mockrefit ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore mock_refit.py "${@:2}"; }
[ "$1" = score ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore score.py "${@:2}"; }
[ "$1" = trend ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore radial_trend.py "${@:2}"; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1; shift
exec "$PY" -u -W ignore resolve_linked.py "$@"
