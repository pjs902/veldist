#!/usr/bin/env bash
# Grid v5 family C smoothing, step 2 (doc 19 section 7): smoothed structure path + exact log_post check, NS+sBH solves on
# the path (both variants), pfseq rebuild (raw sequence kept as *_raw), DYNAMITE hook re-check, comparison + figure.
# Usage (node): bash run_smooth.sh [CORE0]    ~30-60 min, 2 cores, < 8 GB
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CORE0=${1:-144}
PYV=/nexus/posix0/MIA-astro-env/nneum/pesmith/phaseflow-limepy/.venv_jax/bin/python
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
PIN=(nice -n 19 taskset -c "$CORE0-$((CORE0 + 1))")
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$HERE"
"${PIN[@]}" "$PYV" -u pf_smooth_path.py | tee cont/smooth.log
for v in base fsbh46; do
  "${PIN[@]}" "$PYV" -u pf_solve_nodes.py --variant "$v" --xfile cont/smooth.npz --outdir nodes_cont/smooth
done | tee cont/solve_smooth.log
for v in base fsbh46; do
  [ -f "pfseq_${v}_raw.npz" ] || cp "pfseq_${v}.npz" "pfseq_${v}_raw.npz"
  [ -f "mge_pfseq_${v}_ref20k_unit1e5_raw.ecsv" ] || cp "mge_pfseq_${v}_ref20k_unit1e5.ecsv" "mge_pfseq_${v}_ref20k_unit1e5_raw.ecsv"
done
PFSEQ_NODES=nodes_cont/smooth "${PIN[@]}" "$PY" -u build_pfseq.py | tee build_pfseq_smooth.log
MATPLOTLIBRC="$HERE/matplotlibrc_user" "${PIN[@]}" "$PY" -u compare_pfseq.py | tee compare_pfseq.log
( cd "$HERE/.."
  export PYTHONPATH="$W/dynamite-prod:$W/dynamite_analysis-prod:$W/pocomc_pkgs:$HERE" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  for f in pfseq pfseq46; do "${PIN[@]}" "$PY" -u family_c/verify_hook.py "config_${f}_prod_triax.yaml" 2>&1 | grep -v Warning; done
) | tee verify_smooth.log
echo "[$(date -Is)] run_smooth done"
