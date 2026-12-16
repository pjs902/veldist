set -e
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite  # c1b0acb: has rhs_only/chi2_w; kinchi2 self-check proves it reads v4 identically
LIVE=/nexus/posix0/MIA-astro-env/nneum/pesmith/PM_grid/sBH_GP_grid_v4
PRIV=$W/c3/v4priv
MODELS="orblib_003_007/ml03.11 orblib_002_002/ml03.09 orblib_002_010/ml03.06 orblib_002_011/ml03.07 orblib_003_003/ml03.16 orblib_004_004/ml03.10 orblib_003_006/ml03.12 orblib_004_005/ml03.05 orblib_004_010/ml03.08 orblib_000_010/ml03.06"
bash $W/veldist/experiments/fitstat/c3_private_copy.sh $LIVE $PRIV $MODELS
for m in $MODELS; do
  out=$W/c3/rescore_$(echo $m | tr '/' '_').npz
  [ -e $out ] && continue
  python3 $W/veldist/experiments/fitstat/rescore_v4.py $PRIV/config.yaml $m $W/c3/hst_v4_star_terms.npz $out 2>&1 | grep -v "it/s" | tail -40 || echo "FAILED $m"
done
set +e
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" JAX_PLATFORMS=cpu
P=$W/.venv/bin/python; S=$W/veldist/experiments/fitstat/c1.py; R=$W/results_c1
for spec in "gaia $(seq -s ' ' 0 19)" "addback $(seq -s ' ' 0 59)" "tail $(seq -s ' ' 0 29)"; do set -- $spec; t=$1; shift; $P $S $t "$@" 2>>$W/logs/c1_$t.err | grep "^@@" | cut -c3- >> $R/$t.jsonl; done
