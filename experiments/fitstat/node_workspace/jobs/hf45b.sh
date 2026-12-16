set -euo pipefail
# h/2-type test library for model 005 (seed 4243, same orbits): HST velocity grid 45x45 instead of 23x23 (h/1.96).
# Purpose: ground truth for the h-grid star rows (flat and sharpened), docs/row-accuracy-diagnostics.md.
export PYTHONPATH=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/pylib:/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/src:/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dynamite-6aa90a7 MKL_NUM_THREADS=16 OMP_NUM_THREADS=16
PY=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/../ENV_mkl/bin/python; F=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/veldist/experiments/fitstat; P=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/proto
IN=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast_hf45; D=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/noise/orblib_007_005_hf45
# 1. fine HST pack (same stars, frame, range), every other file as in the unsharpened production pack
mkdir -p $IN
for f in /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast_us/*; do ln -sfn "$(readlink -f "$f")" "$IN/$(basename "$f")"; done
rm -f $IN/hst_veldist_pm_2dhist.npz $IN/hst_veldist_pm_2dhist_unsharpened.npz
$PY -u $P/fine_pack.py /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/c3/hst_add_dump.pkl /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/prod/input/NGC5139_perstar_xeast_us/hst_veldist_pm_2dhist_unsharpened.npz 45 $IN
# 2. private copy of gprun's config: same seed as seed4243b, input -> fine pack
bash $F/noise_setup.sh /nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat orblib_007_005 hf45 random_seed=4243 "input_directory=\"$IN/\""
# all-unsharpened config for the exact rows (as noise/*/config_dx.yaml)
sed -e 's|^\(                datafile: "\)hst_veldist_pm_2dhist.npz"$|\1hst_veldist_pm_2dhist_unsharpened.npz"|' \
    -e 's|^\(                datafile: "\)gaia_veldist_pm_2dhist.npz"$|\1gaia_veldist_pm_2dhist_unsharpened.npz"|' $D/config.yaml > $D/config_dx.yaml
test "$(diff $D/config.yaml $D/config_dx.yaml | grep -c '^>')" = 2
# 3. integrate (~18 h)
cd $D && $PY -u $F/noise_build.py $D/config.yaml orblib_007_005/ml02.93
# 4. capture + star rows (sharpened and flat) on the fine library
C=$P/cache_005_hf45
$PY -u $P/direct_exact.py capture $D/config.yaml orblib_007_005/ml02.93 $C
$PY -u $P/direct_exact.py stars $D/config.yaml $C sharp
$PY -u $P/direct_exact.py stars $D/config_dx.yaml $C us
# 5. same orbits? the intrinsic-mass rows do not depend on the velocity grid: must equal the coarse library's
$PY -c "import numpy as np; a=np.load('$C/quad.npz'); b=np.load('$P/cache_005_s4243b/quad.npz'); m=np.char.startswith(a['tags'].astype(str),'intrinsic'); d=np.abs(a['A'][m]-b['A'][m]).max()/np.abs(b['A'][m]).max(); print('intrinsic rows fine vs coarse: max rel diff', d); assert d < 1e-12"
# 6. fixed-weight comparison at the coarse L-BFGS weights (h rows vs h/1.96 rows)
for t in us sharp; do $PY -u $P/direct_exact.py eval $C $t $P/dx_005_c.npz --threads 16 --fallback $P/fb_imbh.npz; done
