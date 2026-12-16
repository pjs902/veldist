set -euo pipefail
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto; O=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto/toy_wide; mkdir -p $O
cd $P
# realistic orbit widths (sd 8-30 km/s vs cell h 7.2), exact vs unsharpened vs sharpened, 8 seeds
for s in 11 12 13 14 15 16 17 18; do $PY -u $P/rl_toy.py 50000 $s 8,30,40 exact,flat,sharp > $O/seed$s.log 2>&1 & done
wait
cat $O/seed*.log
