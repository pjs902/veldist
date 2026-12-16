export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" JAX_PLATFORMS=cpu
$W/.venv/bin/python $W/veldist/experiments/fitstat/c1.py gaia 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19  2>>$W/logs/c1_c1g.err | grep --line-buffered '^@@' | cut -c3- >> $W/results_c1/gaia.jsonl
