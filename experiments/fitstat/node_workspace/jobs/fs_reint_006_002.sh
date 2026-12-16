set -euo pipefail
export FS_ORBLIB=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/faststar/fortran/orblib_new_mirror
test -x $FS_ORBLIB
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/faststar/orbit_tables.py prepare /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/NGC5139_output/models/orblib_006_002 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/faststar/run_006_002 --chunks 8 > /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/faststar/run_006_002.cmds
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/faststar/run_006_002
pids=(); while read -r c; do bash -c "$c" & pids+=($!); done < /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/faststar/run_006_002.cmds; for p in "${pids[@]}"; do wait $p; done
grep -L 'Program Finished' /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/faststar/run_006_002/*_fs_c*.log && exit 1 || true
/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/faststar/orbit_tables.py table /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/gprun/config.yaml orblib_006_002/ml02.95 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/faststar/run_006_002 /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/faststar/table_006_002.npz
