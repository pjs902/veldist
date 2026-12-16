export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"; export JAX_PLATFORMS=cpu; P=$W/.venv/bin/python; S=$W/veldist/experiments/fitstat/c1.py; R=$W/results_c1
set -- "gaia $(seq -s ' ' 0 19)" "addback $(seq -s ' ' 0 59)" "tail $(seq -s ' ' 0 29)"
for spec in "$@"; do set -- $spec; t=$1; shift; $P $S $t "$@" 2>>$W/logs/c1_$t.err | grep "^@@" | cut -c3- >> $R/$t.jsonl; done
