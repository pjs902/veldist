export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" JAX_PLATFORMS=cpu
$W/.venv/bin/python $W/veldist/experiments/fitstat/c1.py addback 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59  2>>$W/logs/c1_c1d2.err | grep --line-buffered '^@@' | stdbuf -oL cut -c3- >> $W/results_c1/addback_b.jsonl
