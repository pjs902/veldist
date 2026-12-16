export FS_ORBLIB=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/faststar/fortran/orblib_new_mirror PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/faststar
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python orbit_tables.py prepare /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/models/orblib_007_005 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/seedtest --with-kin --start 1 --number 6
sed -i '1s/^4242/4243/' /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/seedtest/infil/orblib_fs.in /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/seedtest/infil/orblibbox_fs.in
head -1 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/seedtest/infil/orblib_fs.in
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/seedtest && $FS_ORBLIB < infil/orblib_fs.in > orblib_fs.log &
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/seedtest && $FS_ORBLIB < infil/orblibbox_fs.in > orblibbox_fs.log; wait
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/faststar
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python orbit_tables.py gate /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/models/orblib_007_005 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/seedtest || echo "GATE DIFFERS (seed changes the orbits)"
