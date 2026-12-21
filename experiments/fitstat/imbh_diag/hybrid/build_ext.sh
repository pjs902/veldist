#!/usr/bin/env bash
# Build libmf_hybrid.so = production _mf_nnls.cpp (included unchanged) + hybrid_ext.cpp additions.
# Same compiler flags as dynamite-prod/scripts/build_nnls_engines.sh. ~1-2 min, 1 core.
set -euo pipefail
W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
D=$W/dr4std/imbh_diag/hybrid
SRC=$W/dynamite-prod/dynamite/_mf_nnls.cpp
MKL_INC=${MKL_INC:-/opt/intel/oneapi/mkl/latest/include}
MKL_LIB=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/lib
MKL_FLAGS=()
if [ -f "$MKL_LIB/libmkl_rt.so" ] && [ -d "$MKL_INC" ]; then
  MKL_FLAGS=(-DUSE_MKL -I"$MKL_INC" -L"$MKL_LIB" -Wl,-rpath,"$MKL_LIB" -lmkl_rt)
fi
g++ -O3 -std=c++20 -shared -fPIC -march=x86-64-v4 -mavx512f -mavx512dq -mavx512vl -mavx512bw -mfma -fopenmp \
  -DMF_NNLS_SRC="\"$SRC\"" "$D/hybrid_ext.cpp" ${MKL_FLAGS[@]+"${MKL_FLAGS[@]}"} -lm -o "$D/libmf_hybrid.so"
md5sum "$SRC" > "$D/libmf_hybrid.src.md5"
echo "built $D/libmf_hybrid.so (MKL: ${#MKL_FLAGS[@]} flags)"
