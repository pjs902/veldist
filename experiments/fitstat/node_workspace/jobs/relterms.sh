export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/pylib:/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/src
cd /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3
P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; T=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat/c3_hst_terms.py
$P $T build hst_add_dump.pkl hst_add_terms_parity.npz
$P -c "import numpy as np; a=np.load('hst_add_terms_parity.npz'); b=np.load('hst_v4_star_terms.npz'); print('PARITY', {k: bool(np.array_equal(a[k], b[k])) for k in b.files})"
$P $T build hst_rel_dump.pkl hst_rel_star_terms_sharp.npz sharpen
