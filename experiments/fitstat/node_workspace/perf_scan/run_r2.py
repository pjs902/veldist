#!/usr/bin/env python3
"""Round 2 Hill-Climb:
  1. AoSoA Layout D (32 AVX-512 512-bit FMAs + dual accumulators) vs D_pf (+prefetch)
     vs D_r (ir-inner) vs Layout C (Round 1A winner), <1e-15 parity verified.
  2. RKN Integrator Order & Work-Precision Shootout on real 012_002 E05/E15/E25
     (tube & box, 270 dithers x 50k samples):
       - SIMT8 DPRKN8 FREE76 (Layouts C, D, D_pf, D_r) @ tol=1e-5
       - SIMT8 DPRKN6 FREE   (5 evals/step!)           @ tol=1e-5 & tol=1e-6
       - SIMT8 DPRKN12 HERM5 (17 evals/step!)          @ tol=1e-5
  3. Compiler Shootout: g++ 11.5 (-march=x86-64-v4) vs Intel icpx 2025.2 (-march=znver4).
  4. OpenMP ip_setup_grid: 1 vs 8 vs 16 threads + SHA-256 identity of interpolgrid_v3.

Outputs:
  $W/perf_scan/results/r2_hillclimb.json
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
M012 = W / "dr4std/grid/NGC5139_output/models/orblib_012_002"
SRC_FORT = W / "dprkn8_val/dynamite-dprkn8/legacy_fortran"
ROOT = W / "perf_scan"
BUILD = ROOT / "build_r2"
WORK = ROOT / "work_r2"
RES = ROOT / "results"

_COPY_IGNORE = shutil.ignore_patterns(
    "cuter", "galahad-2.3", "hsl", "orbgen_partgen",
    "*.o", "*.mod", "orblib_new_mirror", "orblib_bar",
    "orbitstart", "orbitstart_bar", "triaxmass", "triaxmassbin", "sbh_probe",
)


def _patch_exports(bdir: Path) -> None:
    ip = bdir / "interpolpotent.f90"
    txt = ip.read_text()
    txt = txt.replace(
        "public :: ip_potent, ip_accel, ip_setup, ip_setup_bar, ip_stop",
        "public :: ip_potent, ip_accel, ip_setup, ip_setup_bar, ip_stop, ip_export_c",
        1,
    )
    txt = txt.replace(
        "real(kind=dp), private, allocatable :: cx(:, :, :), cy(:, :, :), cz(:, :, :)",
        "real(kind=dp), private, allocatable, target :: cx(:, :, :), cy(:, :, :), cz(:, :, :)",
        1,
    )
    exp = """
    subroutine ip_export_c(pcx, pcy, pcz, o_inv_lnr, o_lnrmin, o_inv_eta, o_inv_xi, &
                           o_rmin2, o_rmax2, o_rc3, o_cax, o_cay, o_caz, o_hcore)
        use iso_c_binding, only: c_ptr, c_loc, c_double, c_int
        type(c_ptr), intent(out) :: pcx, pcy, pcz
        real(c_double), intent(out) :: o_inv_lnr, o_lnrmin, o_inv_eta, o_inv_xi
        real(c_double), intent(out) :: o_rmin2, o_rmax2, o_rc3, o_cax, o_cay, o_caz
        integer(c_int), intent(out) :: o_hcore
        pcx = c_loc(cx(0, 0, 0)); pcy = c_loc(cy(0, 0, 0)); pcz = c_loc(cz(0, 0, 0))
        o_inv_lnr = inv_lnrstep; o_lnrmin = lnrminp
        o_inv_eta = inv_etastep; o_inv_xi = inv_xistep
        o_rmin2 = rmin2; o_rmax2 = rmax2; o_rc3 = rc3
        o_cax = core_ax; o_cay = core_ay; o_caz = core_az
        o_hcore = merge(1_c_int, 0_c_int, use_harmonic_core)
    end subroutine ip_export_c
end module interpolpot
"""
    txt = txt.replace("end module interpolpot", exp, 1)
    ip.write_text(txt)


def _prep_run_dir(rdir: Path, link_grid: bool = True) -> None:
    if rdir.exists():
        shutil.rmtree(rdir)
    (rdir / "datfil").mkdir(parents=True)
    os.symlink(M012 / "infil", rdir / "infil")
    if link_grid:
        os.symlink(M012 / "interpolgrid_v3", rdir / "interpolgrid_v3")
    os.symlink(M012 / "datfil/begin.dat", rdir / "datfil/begin.dat")
    os.symlink(M012 / "datfil/beginbox.dat", rdir / "datfil/beginbox.dat")


def _parse_driver_output(txt: str) -> dict:
    lnames = {0: "C", 1: "D", 2: "D_pf", 3: "D_r"}
    res: dict = {"force_parity": {}, "force_ns": {}, "ode": []}
    for m in re.finditer(r"R2_FORCE_PARITY_L(\d):\s*([0-9.Ee+-]+)", txt):
        res["force_parity"][lnames[int(m.group(1))]] = float(m.group(2))
    for m in re.finditer(r"R2_FORCE_NS_L(\d):\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", txt):
        vals = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
        res["force_ns"][lnames[int(m.group(1))]] = {"reps": vals, "min": min(vals), "median": sorted(vals)[1]}
    pat = re.compile(
        r"R2_ODE\s+(\S+)\s+(\S+)\s+r(\d)\s+s=\s*([0-9.]+)\s+nfcn=\s*(\d+)\s+nstep=\s*(\d+)\s+nrej=\s*(\d+)\s+dE_end=\s*([0-9.Ee+-]+)\s+dE_dns=\s*([0-9.Ee+-]+)"
    )
    for m in pat.finditer(txt):
        res["ode"].append({
            "shell": m.group(1), "variant": m.group(2), "rep": int(m.group(3)),
            "sec": float(m.group(4)), "nfcn": int(m.group(5)), "nstep": int(m.group(6)),
            "nrej": int(m.group(7)), "dE_end": float(m.group(8)), "dE_dns": float(m.group(9)),
        })
    return res


def _test_omp_grid_build() -> dict:
    """Verify OpenMP ip_setup_grid produces 100% SHA-256 identical interpolgrid_v3 & measure wall speedup."""
    bdir = ROOT / "build_omp_grid"
    if bdir.exists():
        shutil.rmtree(bdir)
    shutil.copytree(SRC_FORT, bdir, ignore=_COPY_IGNORE)

    # 1. Add !$OMP THREADPRIVATE(gx, gy, gz, gn) to triaxpotent.f90
    tp = bdir / "triaxpotent.f90"
    tt = tp.read_text()
    old_tp = "    integer(kind=i4b), private:: gn  ! global gauss index number"
    assert old_tp in tt
    tt = tt.replace(old_tp, old_tp + "\n    !$OMP THREADPRIVATE(gx, gy, gz, gn)", 1)
    tp.write_text(tt)

    # 2. Add !$OMP PARALLEL DO SCHEDULE(DYNAMIC) on outer (k, j) grid build loop in interpolpotent.f90
    ip = bdir / "interpolpotent.f90"
    it = ip.read_text()
    old_lp = "        do k = 1, nPhi"
    assert old_lp in it
    omp_dir = (
        "        !$OMP PARALLEL DO COLLAPSE(2) SCHEDULE(DYNAMIC) &\n"
        "        !$OMP PRIVATE(k, j, i, xi, c_ph, s_ph, eta, c_th, s_th, r, r3, sc, rho, x, y, z, vx, vy, vz)\n"
        "        do k = 1, nPhi"
    )
    it = it.replace(old_lp, omp_dir, 1)
    ip.write_text(it)

    # Tiny driver calling iniparam() + ip_setup()
    drv = bdir / "grid_bench.f90"
    drv.write_text("""
program grid_bench
    use initial_parameters, only: iniparam
    use interpolpot, only: ip_setup
    implicit none
    call iniparam()
    call ip_setup()
end program grid_bench
""")
    fflags = "-fopenmp -ffast-math -O3 -march=native -fomit-frame-pointer -m64 -funroll-loops -std=legacy"
    fsrcs = "ran1_nr.f sub/numeric_kinds_f.f90 sub/dqxgs.f sub/ellipint.f90 iniparam_f.f90 triaxpotent.f90 dmpotent.f90 interpolpotent.f90 sub/specfunc_beta.f90 sub/numrec_arloc.f grid_bench.f90"
    subprocess.run(f"gfortran {fflags} {fsrcs} -o grid_bench", cwd=bdir, shell=True, check=True)

    ref_sha = hashlib.sha256((M012 / "interpolgrid_v3").read_bytes()).hexdigest()
    runs = {}
    for nth in (1, 8, 16):
        rdir = WORK / f"omp_grid_t{nth}"
        _prep_run_dir(rdir, link_grid=False)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(nth)
        t0 = time.perf_counter()
        p = subprocess.run([str(bdir / "grid_bench")], cwd=rdir, env=env,
                           input="infil/parameters_pot.in\n", text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        wall = time.perf_counter() - t0
        if p.returncode != 0:
            print(p.stdout[-1500:], flush=True)
            raise RuntimeError(f"grid_bench t={nth} failed")
        sha = hashlib.sha256((rdir / "interpolgrid_v3").read_bytes()).hexdigest()
        runs[f"t{nth}"] = {"threads": nth, "wall_s": wall, "sha256": sha[:16], "matches_t1": None, "matches_prod": sha == ref_sha}
        print(f"  [OpenMP ip_setup_grid t={nth:2d}] wall={wall:6.2f}s  sha={sha[:16]}  matches_prod={sha == ref_sha}", flush=True)
        shutil.rmtree(rdir, ignore_errors=True)
    sha1 = runs["t1"]["sha256"]
    for k in runs:
        runs[k]["matches_t1"] = (runs[k]["sha256"] == sha1)
    shutil.rmtree(bdir, ignore_errors=True)
    return {"prod_sha256": ref_sha[:16], "runs": runs}


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if BUILD.exists():
        shutil.rmtree(BUILD)
    shutil.copytree(SRC_FORT, BUILD, ignore=_COPY_IGNORE)
    _patch_exports(BUILD)
    for fn in ("rkn_tableaus_gen.hpp", "fast_orblib_r2.cpp", "r2_hillclimb_driver.f90"):
        shutil.copy2(ROOT / fn, BUILD / fn)

    fflags = "-ffast-math -O3 -march=native -fomit-frame-pointer -m64 -funroll-loops -ffree-line-length-none -std=legacy"
    fsrcs = (
        "ran1_nr.f sub/numeric_kinds_f.f90 sub/dqxgs.f sub/ellipint.f90 "
        "iniparam_f.f90 triaxpotent.f90 dmpotent.f90 interpolpotent.f90 "
        "sub/specfunc_beta.f90 sub/numrec_arloc.f r2_hillclimb_driver.f90"
    )

    print("=== 1. Building & Running Round 2 Driver (g++ 11.5 -march=x86-64-v4) ===", flush=True)
    subprocess.run(
        "g++ -std=c++20 -O3 -march=x86-64-v4 -fno-math-errno -Wall -Wextra -c fast_orblib_r2.cpp -o fast_orblib_r2_gpp.o",
        cwd=BUILD, shell=True, check=True,
    )
    subprocess.run(
        f"gfortran {fflags} {fsrcs} fast_orblib_r2_gpp.o -lstdc++ -lm -o r2_driver_gpp",
        cwd=BUILD, shell=True, check=True,
    )

    rdir = WORK / "r2_gpp"
    _prep_run_dir(rdir)
    cmds = ["infil/parameters_pot.in"]
    for bfile in ("datfil/begin.dat", "datfil/beginbox.dat"):
        for e in (5, 15, 25):
            start_b = (e - 1) * 500 + (13 - 1) * 20 + 1
            cmds.append(f"'{bfile}' {e} {start_b} 10 50000")
    p = subprocess.run([str(BUILD / "r2_driver_gpp")], cwd=rdir, input="\n".join(cmds) + "\n",
                       text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(p.stdout, flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"r2_driver_gpp failed rc={p.returncode}")
    gpp_res = _parse_driver_output(p.stdout)
    shutil.rmtree(rdir, ignore_errors=True)

    # 2. Intel icpx 2025.2 head-to-head shootout (force + E15 tube & box)
    print("\n=== 2. Compiler Shootout: Intel icpx 2025.2 (-march=znver4 -qopt-zmm-usage=high) ===", flush=True)
    icpx = "/opt/intel/oneapi/2025.2/bin/icpx"
    icpx_res: dict = {}
    if Path(icpx).exists():
        env_i = os.environ.copy()
        env_i["LD_LIBRARY_PATH"] = "/opt/intel/oneapi/2025.2/lib:" + env_i.get("LD_LIBRARY_PATH", "")
        c_p = subprocess.run(
            f"{icpx} -std=c++20 -O3 -march=znver4 -qopt-zmm-usage=high -fno-math-errno -c fast_orblib_r2.cpp -o fast_orblib_r2_icpx.o",
            cwd=BUILD, env=env_i, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if c_p.returncode == 0:
            l_p = subprocess.run(
                f"gfortran {fflags} {fsrcs} fast_orblib_r2_icpx.o -lstdc++ -lm -o r2_driver_icpx",
                cwd=BUILD, env=env_i, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            if l_p.returncode == 0:
                rdir2 = WORK / "r2_icpx"
                _prep_run_dir(rdir2)
                cmds2 = [
                    "infil/parameters_pot.in",
                    f"'datfil/begin.dat' 15 {(15-1)*500 + 12*20 + 1} 10 50000",
                    f"'datfil/beginbox.dat' 15 {(15-1)*500 + 12*20 + 1} 10 50000",
                ]
                pi = subprocess.run([str(BUILD / "r2_driver_icpx")], cwd=rdir2, env=env_i,
                                    input="\n".join(cmds2) + "\n", text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                print(pi.stdout, flush=True)
                if pi.returncode == 0:
                    icpx_res = _parse_driver_output(pi.stdout)
                else:
                    icpx_res = {"error": f"run failed rc={pi.returncode}"}
                shutil.rmtree(rdir2, ignore_errors=True)
            else:
                icpx_res = {"error": f"link failed: {l_p.stdout[-400:]}"}
        else:
            icpx_res = {"error": f"compile failed: {c_p.stdout[-400:]}"}
    else:
        icpx_res = {"error": "icpx not found"}

    # 3. OpenMP ip_setup_grid exactness + speedup
    print("\n=== 3. OpenMP ip_setup_grid Exactness & Speedup (1 vs 8 vs 16 threads) ===", flush=True)
    omp_res = _test_omp_grid_build()

    out = {"gpp": gpp_res, "icpx": icpx_res, "omp_grid": omp_res}
    out_path = RES / "r2_hillclimb.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nR2_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
