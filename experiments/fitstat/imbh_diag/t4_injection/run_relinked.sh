#!/usr/bin/env bash
# resolve_linked.py: THREADS MODE PACK MODEL  (~60-80 GB, one Gram solve)  |  read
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
[ "$1" = straycheck ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore resolve_linked.py straycheck; }
[ "$1" = brightscan ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore resolve_linked.py brightscan; }
[ "$1" = equip ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore equip_scan.py "${@:2}"; }
[ "$1" = etacheck ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore eta_groups.py "${@:2}"; }
[ "$1" = core ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore core_scan.py; }
[ "$1" = massscan ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore mass_scan.py; }
[ "$1" = mockscan ] && { export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; p=(); for b in 0 1 2 3 4 5 6 7; do "$PY" -u -W ignore mock_scan.py $b & p+=($!); done; for x in "${p[@]}"; do wait "$x"; done; exec "$PY" -u -W ignore mock_scan.py read; }
[ "$1" = etaprior ] && { export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; p=(); for b in 0 1 2 3 4 5 6 7; do "$PY" -u -W ignore eta_prior.py $b & p+=($!); done; for x in "${p[@]}"; do wait "$x" || exit 1; done; exec "$PY" -u -W ignore eta_prior.py read; }
[ "$1" = mockread ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore mock_scan.py "$2"; }
[ "$1" = enclosed ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore enclosed.py "${@:2}"; }
[ "$1" = realscan ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore real_scan.py "${@:2}"; }
[ "$1" = rowtest ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore row_test.py; }
[ "$1" = outerlean ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore outer_lean.py; }
[ "$1" = musesubset ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore muse_subset.py; }
[ "$1" = mlcheck ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore ml_check.py; }
[ "$1" = brighttruth ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore bright_truth.py "${@:2}"; }
[ "$1" = fullterms ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore full_terms.py; }
[ "$1" = fullread ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore full_read.py; }
[ "$1" = mockrefit ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore mock_refit.py "${@:2}"; }
[ "$1" = score ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore score.py "${@:2}"; }
[ "$1" = densityread ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore density_read.py "${@:2}"; }
[ "$1" = covtest ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore cov_test.py "${@:2}"; }
[ "$1" = off ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore off_line.py "${@:2}"; }
[ "$1" = masses7 ] && { export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; exec "$PY" -u -W ignore mass_shift.py; }
[ "$1" = stray ] && { export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore contamination_scan.py "${@:2}"; }
[ "$1" = floor ] && { shift; export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8; exec "$PY" -u -W ignore floor_scan.py "$@"; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1; shift
exec "$PY" -u -W ignore resolve_linked.py "$@"
