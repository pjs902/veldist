#!/usr/bin/env python3
"""Round 1A Hill-Climb: C++20 AVX-512 Force + 8-Lane SIMT DPRKN8 (Dense76 & FREE76) + Intel ifx check.

Builds in an isolated directory ($W/perf_scan/build_r1a), never touching
$W/dynamite-prod or $W/dprkn8_val. Runs ABAB-interleaved force and real-orbit
ODE benchmarks on 012_002 (E05, E15, E25 tube & box, 10 bundles = 270 dithers each)
with strict force parity (<1e-14) and endpoint+dense energy conservation checks.

Outputs:
  $W/perf_scan/results/r1a_force_ode.json
"""

from __future__ import annotations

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
BUILD = ROOT / "build_r1a"
WORK = ROOT / "work_r1a"
RES = ROOT / "results"

_COPY_IGNORE = shutil.ignore_patterns(
    "cuter", "galahad-2.3", "hsl", "orbgen_partgen",
    "*.o", "*.mod", "orblib_new_mirror", "orblib_bar",
    "orbitstart", "orbitstart_bar", "triaxmass", "triaxmassbin", "sbh_probe",
)


def _patch_exports(bdir: Path) -> None:
    """Expose cx/cy/cz pointers & NFW constants cleanly via Fortran helpers."""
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
    export_sub = """
    subroutine ip_export_c(pcx, pcy, pcz, o_inv_lnr, o_lnrmin, o_inv_eta, o_inv_xi, &
                           o_rmin2, o_rmax2, o_rc3, o_cax, o_cay, o_caz, o_hcore)
        use iso_c_binding, only: c_ptr, c_loc, c_double, c_int
        type(c_ptr), intent(out) :: pcx, pcy, pcz
        real(c_double), intent(out) :: o_inv_lnr, o_lnrmin, o_inv_eta, o_inv_xi
        real(c_double), intent(out) :: o_rmin2, o_rmax2, o_rc3, o_cax, o_cay, o_caz
        integer(c_int), intent(out) :: o_hcore
        pcx = c_loc(cx(0, 0, 0))
        pcy = c_loc(cy(0, 0, 0))
        pcz = c_loc(cz(0, 0, 0))
        o_inv_lnr = inv_lnrstep; o_lnrmin = lnrminp
        o_inv_eta = inv_etastep; o_inv_xi = inv_xistep
        o_rmin2 = rmin2; o_rmax2 = rmax2; o_rc3 = rc3
        o_cax = core_ax; o_cay = core_ay; o_caz = core_az
        o_hcore = merge(1_c_int, 0_c_int, use_harmonic_core)
    end subroutine ip_export_c
end module interpolpot
"""
    txt = txt.replace("end module interpolpot", export_sub, 1)
    ip.write_text(txt)

    dm = bdir / "dmpotent.f90"
    dtxt = dm.read_text()
    dtxt = dtxt.replace(
        "public:: dm_setup",
        "public:: dm_setup, dm_export_nfw_c",
        1,
    )
    dm_exp = """
    subroutine dm_export_nfw_c(o_rhoc, o_rc)
        use iso_c_binding, only: c_double
        real(c_double), intent(out) :: o_rhoc, o_rc
        o_rhoc = rhoc
        o_rc = rc
    end subroutine dm_export_nfw_c
end module dmpotent
"""
    dtxt = dtxt.replace("end module dmpotent", dm_exp, 1)
    dm.write_text(dtxt)


def _prep_run_dir(rdir: Path) -> None:
    if rdir.exists():
        shutil.rmtree(rdir)
    (rdir / "datfil").mkdir(parents=True)
    os.symlink(M012 / "infil", rdir / "infil")
    os.symlink(M012 / "interpolgrid_v3", rdir / "interpolgrid_v3")
    os.symlink(M012 / "datfil/begin.dat", rdir / "datfil/begin.dat")
    os.symlink(M012 / "datfil/beginbox.dat", rdir / "datfil/beginbox.dat")


def _test_ifx_build(src_fort: Path) -> dict:
    """Test Intel ifx 2025.3 (module-ordered build) vs gfortran on E15 Box (5 bundles)."""
    ifx_dir = ROOT / "build_ifx_check"
    if ifx_dir.exists():
        shutil.rmtree(ifx_dir)
    shutil.copytree(src_fort, ifx_dir, ignore=_COPY_IGNORE)
    env = os.environ.copy()
    lib_dirs = [
        "/opt/intel/oneapi/2025.3/lib",
        "/opt/intel/oneapi/compiler/2025.3/lib",
        "/opt/intel/oneapi/2024.0/lib",
    ]
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    ifx = "/opt/intel/oneapi/2025.3/bin/ifx"
    # Compile step by step in dependency order so modules are visible cleanly
    srcs = [
        "ran1_nr.f", "sub/numeric_kinds_f.f90", "sub/dqxgs.f", "sub/ellipint.f90",
        "iniparam_f.f90", "triaxpotent.f90", "dmpotent.f90", "interpolpotent.f90",
        "sub/specfunc_beta.f90", "sub/numrec_arloc.f", "sub/dop853.f",
        "dprkn_integrators.f90", "orblib_f_new_mirror.f90", "orblibprogram.f90",
    ]
    objs = []
    out: dict = {}
    for s in srcs:
        obj = Path(s).stem + ".o"
        p = subprocess.run(
            f"{ifx} -O3 -march=znver4 -qopt-zmm-usage=high -fp-model=fast=2 -c {s} -o {obj}",
            cwd=ifx_dir, env=env, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if p.returncode != 0:
            print(f"  [ifx] compile failed on {s}:\n{p.stdout[-800:]}", flush=True)
            out["error"] = f"compile failed on {s}: {p.stdout[-400:]}"
            shutil.rmtree(ifx_dir, ignore_errors=True)
            return out
        objs.append(obj)
    p = subprocess.run(
        f"{ifx} -O3 -march=znver4 -fp-model=fast=2 {' '.join(objs)} -o orblib_new_mirror",
        cwd=ifx_dir, env=env, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if p.returncode != 0:
        print(f"  [ifx] link failed:\n{p.stdout[-800:]}", flush=True)
        out["error"] = f"link failed: {p.stdout[-400:]}"
        shutil.rmtree(ifx_dir, ignore_errors=True)
        return out
    print("  [ifx 2025.3] BUILD SUCCEEDED!", flush=True)

    # Run E15 Box 5 bundles (PSF=0) for DOP853 & DPRKN8 (interleaved with gfortran baseline!)
    gfort_exe = W / "dprkn8_val/dynamite-dprkn8/legacy_fortran/orblib_new_mirror"
    ifx_exe = ifx_dir / "orblib_new_mirror"
    start = (15 - 1) * 500 + (13 - 1) * 20 + 1
    lines = (M012 / "infil/orblibbox.in").read_text().splitlines()
    in_lines = []
    for line in lines:
        if "[starting orbit]" in line:
            in_lines.append(f"{start}\t[starting orbit]")
        elif "[orbits to integrate" in line:
            in_lines.append("5\t[orbits to integrate]")
        elif "[weight, sigma of comp 1 of kins psf" in line:
            in_lines.append(f"1.0 0.0\t[{line.split('[', 1)[1]}")
        else:
            in_lines.append(line)
    in_txt = "\n".join(in_lines) + "\n"

    runs = []
    for rep in range(2):
        for cname, exe_p in [("gfort_prod", gfort_exe), ("ifx_znver4", ifx_exe)]:
            for integ in ("dop853", "dprkn8"):
                rdir = WORK / f"ifx_{cname}_{integ}_r{rep}"
                _prep_run_dir(rdir)
                e2 = env.copy()
                e2["DYNAMITE_INTEGRATOR"] = integ
                e2["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
                t0 = time.perf_counter()
                pr = subprocess.run([str(exe_p)], cwd=rdir, env=e2, input=in_txt, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
                wall = time.perf_counter() - t0
                m = re.search(r"Time spent calculating\s*:\s*([0-9.Ee+-]+)", pr.stdout)
                cpu = float(m.group(1)) if m else wall
                m2 = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)", pr.stdout)
                nfcn = int(m2.group(2)) if m2 else 0
                runs.append({"compiler": cname, "integrator": integ, "rep": rep, "cpu_s": cpu, "wall_s": wall, "nfcn": nfcn})
                print(f"  [Compiler {cname:11s} {integ:6s} r{rep}] cpu={cpu:.2f}s wall={wall:.2f}s nfcn={nfcn}", flush=True)
                shutil.rmtree(rdir, ignore_errors=True)
    out["runs"] = runs
    shutil.rmtree(ifx_dir, ignore_errors=True)
    return out


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if BUILD.exists():
        shutil.rmtree(BUILD)
    shutil.copytree(SRC_FORT, BUILD, ignore=_COPY_IGNORE)
    _patch_exports(BUILD)
    shutil.copy2(ROOT / "fast_orblib_kernels.cpp", BUILD / "fast_orblib_kernels.cpp")
    shutil.copy2(ROOT / "r1_force_ode_driver.f90", BUILD / "r1_force_ode_driver.f90")

    print("=== Compiling C++20 AVX-512 kernel + Fortran driver ===", flush=True)
    subprocess.run(
        "g++ -std=c++20 -O3 -march=x86-64-v4 -fno-math-errno -Wall -Wextra -c fast_orblib_kernels.cpp -o fast_orblib_kernels.o",
        cwd=BUILD, shell=True, check=True,
    )
    fflags = "-ffast-math -O3 -march=native -fomit-frame-pointer -m64 -funroll-loops -ffree-line-length-none -std=legacy"
    fsrcs = (
        "ran1_nr.f sub/numeric_kinds_f.f90 sub/dqxgs.f sub/ellipint.f90 "
        "iniparam_f.f90 triaxpotent.f90 dmpotent.f90 interpolpotent.f90 "
        "sub/specfunc_beta.f90 sub/numrec_arloc.f dprkn_integrators.f90 "
        "r1_force_ode_driver.f90"
    )
    subprocess.run(
        f"gfortran {fflags} {fsrcs} fast_orblib_kernels.o -lstdc++ -lm -o r1_force_ode_driver",
        cwd=BUILD, shell=True, check=True,
    )

    print("\n=== Running Force & 8-Lane AVX-512 SIMT ODE Benchmarks (012_002 E05/E15/E25) ===", flush=True)
    rdir = WORK / "r1a_run"
    _prep_run_dir(rdir)
    # Stdin: parameters_pot.in followed by shell commands (begin_file, shell_e, start_bundle, n_bundles, n_pts)
    cmds = ["infil/parameters_pot.in"]
    for bfile in ("datfil/begin.dat", "datfil/beginbox.dat"):
        for e in (5, 15, 25):
            start_b = (e - 1) * 500 + (13 - 1) * 20 + 1
            cmds.append(f"'{bfile}' {e} {start_b} 10 50000")
    inp = "\n".join(cmds) + "\n"

    p = subprocess.run(
        [str(BUILD / "r1_force_ode_driver")],
        cwd=rdir, input=inp, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    print(p.stdout, flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"r1_force_ode_driver failed with rc={p.returncode}")

    # Parse structured outputs
    force_res: dict = {"parity": {}, "ns_per_call": {}}
    m = re.search(r"FORCE_NFW1_VS_NFW0_MAX_REL:\s*([0-9.Ee+-]+)", p.stdout)
    if m:
        force_res["nfw1_vs_nfw0_max_rel"] = float(m.group(1))
    vnames = {
        1: "fort_nfw1", 2: "fort_nfw0",
        3: "cpp_scal_A_nfw0", 4: "cpp_scal_B_nfw0", 5: "cpp_scal_C_nfw0",
        6: "cpp_vec8_A_nfw0", 7: "cpp_vec8_C_nfw0", 8: "cpp_vec8_C_nfw1",
    }
    for m in re.finditer(r"FORCE_PARITY_V(\d)_MAX_REL:\s*([0-9.Ee+-]+)", p.stdout):
        force_res["parity"][vnames[int(m.group(1))]] = float(m.group(2))
    for m in re.finditer(r"FORCE_NS_V(\d):\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", p.stdout):
        vals = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
        force_res["ns_per_call"][vnames[int(m.group(1))]] = {
            "reps": vals, "median": sorted(vals)[1], "min": min(vals),
        }

    ode_rows = []
    for m in re.finditer(
        r"ODE\s+(\S+)\s+(\S+)\s+r(\d)\s+s=\s*([0-9.]+)\s+nfcn=\s*(\d+)\s+nstep=\s*(\d+)\s+dE_end=\s*([0-9.Ee+-]+)\s+dE_dns=\s*([0-9.Ee+-]+)",
        p.stdout,
    ):
        ode_rows.append({
            "shell": m.group(1), "variant": m.group(2), "rep": int(m.group(3)),
            "sec": float(m.group(4)), "nfcn": int(m.group(5)), "nstep": int(m.group(6)),
            "dE_end": float(m.group(7)), "dE_dns": float(m.group(8)),
        })

    print("\n=== Testing Intel ifx 2025.3 (module-ordered build) vs gfortran ===", flush=True)
    ifx_res = _test_ifx_build(SRC_FORT)

    out_path = RES / "r1a_force_ode.json"
    out_path.write_text(json.dumps({"force": force_res, "ode": ode_rows, "ifx": ifx_res}, indent=2) + "\n")
    shutil.rmtree(WORK, ignore_errors=True)
    shutil.rmtree(BUILD, ignore_errors=True)
    print(f"R1A_BENCH_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
