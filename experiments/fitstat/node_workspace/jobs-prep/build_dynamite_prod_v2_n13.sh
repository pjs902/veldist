#!/usr/bin/env bash
# Build & verify consolidated pjs902/dynamite feature/production (perf-scan + nnls-hillclimb)
# into $W/dynamite-prod-v2 on astro-node-13 (leaving $W/dynamite-prod untouched while live
# mfloor_* / ab_hst_emp_n11 jobs finish; coordinator swaps dynamite-prod-v2 -> dynamite-prod).
#
# Compiles:
#   1. legacy_fortran (make nogal triaxmass triaxmassbin sbh_probe; auto-detects Intel icpx 2026.1
#      + gfortran OpenMP interpolgrid)
#   2. dynamite/libfast_orblib.so (C/OpenMP)
#   3. dynamite/libmf_nnls.so & dynamite/libqp_gram.so via scripts/build_nnls_engines.sh (g++ + MKL GNU)
# Verifies:
#   4. Full pytest unit suite on ENV_mkl (21 modules incl. C-ext, Fortran, NNLS, float32 PM, DPRKN8)
#   5. 1-model fused AVX-512 DPRKN8 + DYNAMITE_PM_FLOAT32=1 orblib_new_mirror smoke check (012_tub_E05)
#      + C _fast_orblib & libmf_nnls.so float32 read check
#   6. 1-model full 45,000-orbit mf_wseqp E2E production API verification (orblib_012_002/ml02.91)
#
# Footprint: 16 cores, ~26 GiB peak RAM (during 45k mf_wseqp E2E), ~5-7 min wall time on astro-node-13.
set -euo pipefail

W=/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat
E=/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl
PY="$E/bin/python"
DYN="$W/dynamite-prod-v2"

unset OMP_PROC_BIND OMP_PLACES KMP_AFFINITY || true
export GOMP_SPINCOUNT=0
export MKL_THREADING_LAYER=GNU
export MKL_ENABLE_INSTRUCTIONS=AVX512_E4

echo "=== 0. Host & compiler check ==="
hostname
ls -l /opt/intel/oneapi/compiler/latest/bin/icpx /opt/intel/oneapi/mkl/latest/include/mkl.h "$E/lib/libmkl_rt.so"

echo "=== 1. Clone/update $DYN on feature/production ($W/dynamite-prod untouched) ==="
if [ -d "$DYN/.git" ]; then
    git -C "$DYN" fetch origin feature/production
    git -C "$DYN" checkout -B feature/production origin/feature/production
else
    git clone --branch feature/production --single-branch https://github.com/pjs902/dynamite.git "$DYN"
fi
git -C "$DYN" log -n 5 --oneline --graph

echo "=== 2. Build legacy_fortran (auto-icpx 2026.1 + gfortran OpenMP) ==="
cd "$DYN/legacy_fortran"
make clean
make nogal triaxmass triaxmassbin sbh_probe
ls -lh orbitstart orbitstart_bar orblib_new_mirror orblib_bar triaxmass triaxmassbin sbh_probe
echo "--- ldd orblib_new_mirror (confirm Intel svml/imf linked) ---"
ldd orblib_new_mirror | grep -E 'svml|imf|irc|gomp' || true

echo "=== 3. Build C/OpenMP dynamite/libfast_orblib.so ==="
cd "$DYN/dynamite"
gcc -O3 -march=native -fopenmp -shared -fPIC -Wall -Wextra _fast_orblib.c -o libfast_orblib.so -lm
ls -lh libfast_orblib.so

echo "=== 4. Build C++20/OpenMP/MKL dynamite/libmf_nnls.so & libqp_gram.so (g++ + MKL GNU) ==="
MKL_LIB="$E/lib" MKL_INC=/opt/intel/oneapi/mkl/latest/include bash "$DYN/scripts/build_nnls_engines.sh"
ls -lh "$DYN/dynamite/libmf_nnls.so" "$DYN/dynamite/libqp_gram.so"
echo "--- verify zero libiomp5 dependency on NNLS engines ---"
if ldd "$DYN/dynamite/libmf_nnls.so" "$DYN/dynamite/libqp_gram.so" | grep -q libiomp5; then
    echo "ERROR: unexpected libiomp5 dependency!" >&2
    exit 1
fi
PYTHONPATH="$DYN" "$PY" -c "
from dynamite import _fast_orblib, _mf_nnls, _qp_gram
assert _fast_orblib.available(), 'libfast_orblib.so not loaded'
assert _mf_nnls.available(), 'libmf_nnls.so not loaded'
assert _qp_gram.available(), 'libqp_gram.so not loaded'
print('ALL NATIVE ENGINES OK: libfast_orblib.so, libmf_nnls.so, libqp_gram.so')
"

echo "=== 5. Run full pytest suite on ENV_mkl (21 modules) ==="
cd "$DYN"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$DYN" "$PY" -m pytest -q \
  dev_tests/test_admm_polish.py \
  dev_tests/test_ridge_kl.py \
  dev_tests/test_intrinsic_mass_mode.py \
  dev_tests/test_nnls_wseqp.py \
  dev_tests/test_pm_float32_reader.py \
  dev_tests/test_fast_orblib_bounds.py \
  dev_tests/test_dprkn8_config.py \
  dev_tests/test_v2_option_b_ml.py \
  dev_tests/test_admm_free_p.py \
  dev_tests/test_admm_mixed_precision.py \
  dev_tests/test_admm_relaxation.py \
  dev_tests/test_orblib_io_speedups.py \
  dev_tests/test_orblib_failure_hygiene.py \
  dev_tests/test_psf_rng_chunk_invariance.py \
  dev_tests/test_zero_error_guard.py \
  dev_tests/test_array_contracts.py \
  dev_tests/test_gram_aperture_groups.py \
  dev_tests/test_combine_mirror_aperture_locality.py \
  dev_tests/test_fit_exclude_sets.py \
  dev_tests/test_hold_across_passes.py \
  dev_tests/test_sbh_fortran.py

echo "=== 6. Smoke check A: fused AVX-512 DPRKN8 + DYNAMITE_PM_FLOAT32=1 on 012_tub_E05 ==="
PYTHONPATH="$DYN" "$PY" -u - <<'PYEOF'
import os, re, shutil, subprocess, tempfile, time
from pathlib import Path
from dynamite import _fast_orblib

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DYN = W / "dynamite-prod-v2"
M012 = W / "dr4std/grid/NGC5139_output/models/orblib_012_002"
exe = DYN / "legacy_fortran/orblib_new_mirror"

in_lines = []
for line in (M012 / "infil/orblib.in").read_text().splitlines():
    if "[starting orbit]" in line:
        in_lines.append("2241\t[starting orbit]")
    elif "[orbits to integrate" in line:
        in_lines.append("10\t[orbits to integrate]")
    elif "[weight, sigma of comp 1 of kins psf" in line:
        in_lines.append(f"1.0 0.0\t[{line.split('[', 1)[1]}")
    else:
        in_lines.append(line)
in_txt = "\n".join(in_lines) + "\n"

tmp = Path(tempfile.mkdtemp(prefix="smoke_fused_", dir=str(W / "tmp")))
try:
    (tmp / "datfil").mkdir()
    os.symlink(M012 / "infil", tmp / "infil")
    os.symlink(M012 / "interpolgrid_v3", tmp / "interpolgrid_v3")
    os.symlink(M012 / "datfil/begin.dat", tmp / "datfil/begin.dat")
    env = os.environ.copy()
    env.update({
        "DYNAMITE_INTEGRATOR": "dprkn8",
        "DYNAMITE_PM_FLOAT32": "1",
        "DYNAMITE_QGRID_LIGHT_ONLY": "1",
        "OMP_NUM_THREADS": "1",
    })
    t0 = time.perf_counter()
    proc = subprocess.run([str(exe)], cwd=tmp, env=env, input=in_txt, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    wall = time.perf_counter() - t0
    assert proc.returncode == 0, proc.stdout[-1500:]
    fused = "FUSED C++20 AVX-512 SIMT8 DPRKN8" in proc.stdout
    pm_path = tmp / "datfil/orblib_pm_hist.dat"
    assert pm_path.is_file() and pm_path.stat().st_size > 0
    m_cpu = re.search(r"Time spent calculating\s*:\s*([0-9.Ee+-]+)", proc.stdout)
    cpu_s = float(m_cpu.group(1)) if m_cpu else wall
    print(f"012_tub_E05 fused={fused} cpu={cpu_s:.2f}s wall={wall:.2f}s pm_f32_bytes={pm_path.stat().st_size}")
    assert fused, "Expected FUSED C++20 AVX-512 SIMT8 DPRKN8 active!"
    # Walk the real float32 PM output via compiled libfast_orblib.so (10 orbits * 1019 PM aps = 10190 pairs)
    w = _fast_orblib.walk_pm_records_file(str(pm_path), 10 * 1019)
    assert w is not None and int(w[4].sum()) > 0
    print(f"libfast_orblib.so walk_pm_records_file OK: nnz_vals={int(w[4].sum())}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
PYEOF

echo "=== 7. Smoke check B: full 45,000-orbit mf_wseqp E2E production API (orblib_012_002/ml02.91) ==="
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 \
  "$PY" -u "$W/nnls_hillclimb/scripts/verify_dynamite_prod_integration.py" "$DYN"

echo "=== ALL BUILD AND E2E VERIFICATION CHECKS PASSED FOR $DYN ==="
