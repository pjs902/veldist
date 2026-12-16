export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
set -e
export PFIG_MODEL=orblib_001_001/ml02.96:529691.4610111952
export PFIG_WEIGHTS=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prodone/prod_orblib_001_001_ml02.96.npz:w_new
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/paperfig/qo
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u make_intmoms.py
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u orbit_props.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/paperfig/shadow_orblib_001_001/NGC5139_output/models/orblib_001_001 ml02.96_prod props_001_001_prod1.npz
/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u cell_moments.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/paperfig/shadow_orblib_001_001/NGC5139_output/models/orblib_001_001 props_001_001_prod1.npz cells_001_001_prod1.npz
export PFIG_PROPS=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/paperfig/qo/props_001_001_prod1.npz PFIG_CELLS=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/paperfig/qo/cells_001_001_prod1.npz
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/paperfig && /nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/python -u extract_orbits.py
