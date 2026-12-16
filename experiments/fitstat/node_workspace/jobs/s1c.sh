export MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-2636fae
export DYNAMITE_GRAM_PROFILE=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed/s1c_profile.json
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python -u /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed/s1_resolve.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/config.yaml orblib_001_001/ml02.96 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/prod_orblib_001_001_ml02.96.npz /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/speed/s1c_k10_f06_T16.npz 10 0.6 &
P=$!
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/py-spy record --nonblocking -r 2 -f raw -o /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prof/s1c_full.txt -p $P > /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prof/s1c_spy.log 2>&1
wait $P
