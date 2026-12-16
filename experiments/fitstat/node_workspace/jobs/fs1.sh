export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"; export JAX_PLATFORMS=cpu; P=$W/.venv/bin/python; mkdir -p $W/results
for spec in "edge $(seq -s " " 0 9)" "tail $(seq -s " " 0 19)" "outlier $(seq -s " " 0 9)" "calib $(seq -s " " 0 29)"; do set -- $spec; t=$1; shift; $P $W/fitstat.py $t "$@" 2>/dev/null | grep "^{" >> $W/results/$t.jsonl; done
