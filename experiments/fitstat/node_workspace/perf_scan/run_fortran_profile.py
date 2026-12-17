#!/usr/bin/env python3
"""Fine-grained Fortran integration & binning profiler + micro-benchmarks.

Instruments an isolated copy of dynamite-dprkn8 (never touching $W/dynamite-prod
or $W/dprkn8_val) with nanosecond system_clock timers across every phase of
orblib_new_mirror, runs real 012_002 tube & box shells (E05, E15, E25) comparing
DOP853 vs DPRKN8, Grid v1 (LVM PSF=1) vs Grid v3 (PSF=0), and sampling=50k vs 25k,
and runs standalone micro-benchmarks for ip_accel, NFW ghost halo, qgrid lookup,
pow() overhead, tp_accel, and compiler flags.

Outputs:
  $W/perf_scan/results/fortran_profile.json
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
BUILD = ROOT / "build_prof"
WORK = ROOT / "work_prof"
RES = ROOT / "results"

# 012_002 grid: 30 E x 25 I2 x 20 I3 = 15,000 bundles (500 per E shell)
PER_SHELL = 500
I2_MID = 13  # middle I2 slice (20 bundles)
NB = 10  # 10 bundles = 270 dithers per shell -> fast & representative
SHELLS = (5, 15, 25)


def _patch_instrumented_orblib(src_dir: Path) -> None:
    """Add nanosecond system_clock timers around coarse per-dither/orbit phases."""
    f_path = src_dir / "orblib_f_new_mirror.f90"
    txt = f_path.read_text()

    # 1. Add a lightweight timing module at the very top of orblib_f_new_mirror.f90
    prof_mod = """module perf_prof_mod
    use numeric_kinds, only: dp, i4b
    implicit none
    integer(kind=8), public :: pt_rate = 1_8
    integer(kind=8), public :: pt_reset = 0_8, pt_integ_core = 0_8, pt_integ_copy = 0_8
    integer(kind=8), public :: pt_integ_energy = 0_8, pt_orbtype_core = 0_8, pt_orbtype_m2 = 0_8
    integer(kind=8), public :: pt_qgrid = 0_8, pt_project = 0_8, pt_psf = 0_8
    integer(kind=8), public :: pt_write = 0_8, pt_hist_ap(16) = 0_8
    integer(kind=8), public :: pt_rkn_dense_steps = 0_8
contains
    subroutine perf_prof_init()
        call system_clock(count_rate=pt_rate)
    end subroutine perf_prof_init
    subroutine perf_prof_report()
        real(kind=dp) :: inv_r
        integer(kind=i4b) :: k
        inv_r = 1.0_dp / max(real(pt_rate, dp), 1.0_dp)
        print '(A,F12.6)', '  * PROF_RESET_S: ', real(pt_reset, dp) * inv_r
        print '(A,F12.6)', '  * PROF_INTEG_CORE_S: ', real(pt_integ_core, dp) * inv_r
        print '(A,F12.6)', '  * PROF_INTEG_COPY_S: ', real(pt_integ_copy, dp) * inv_r
        print '(A,F12.6)', '  * PROF_INTEG_ENERGY_S: ', real(pt_integ_energy, dp) * inv_r
        print '(A,F12.6)', '  * PROF_ORBTYPE_CORE_S: ', real(pt_orbtype_core, dp) * inv_r
        print '(A,F12.6)', '  * PROF_ORBTYPE_M2_S: ', real(pt_orbtype_m2, dp) * inv_r
        print '(A,F12.6)', '  * PROF_QGRID_S: ', real(pt_qgrid, dp) * inv_r
        print '(A,F12.6)', '  * PROF_PROJECT_S: ', real(pt_project, dp) * inv_r
        print '(A,F12.6)', '  * PROF_PSF_S: ', real(pt_psf, dp) * inv_r
        print '(A,F12.6)', '  * PROF_WRITE_S: ', real(pt_write, dp) * inv_r
        do k = 1, 8
            if (pt_hist_ap(k) > 0_8) then
                print '(A,I2,A,F12.6)', '  * PROF_HIST_AP_', k, '_S: ', real(pt_hist_ap(k), dp) * inv_r
            end if
        end do
        print '(A,I14)', '  * PROF_RKN_DENSE_STEPS: ', pt_rkn_dense_steps
    end subroutine perf_prof_report
end module perf_prof_mod

"""
    txt = prof_mod + txt

    # 2. Instrument real_integrator: energy, core integrator, array copies
    old_ri_use = "        use dprkn_mod, only: dprkn8_integrate"
    new_ri_use = (
        "        use dprkn_mod, only: dprkn8_integrate\n"
        "        use perf_prof_mod, only: pt_integ_core, pt_integ_copy, pt_integ_energy\n"
        "        integer(kind=8) :: pc0, pc1"
    )
    assert old_ri_use in txt, "missing dprkn_mod use"
    txt = txt.replace(old_ri_use, new_ri_use, 1)

    old_ebeg = "        call computer_energy(Y, Ebeg)"
    new_ebeg = (
        "        call system_clock(pc0)\n"
        "        call computer_energy(Y, Ebeg)\n"
        "        call system_clock(pc1); pt_integ_energy = pt_integ_energy + (pc1 - pc0)"
    )
    assert old_ebeg in txt, "missing Ebeg"
    txt = txt.replace(old_ebeg, new_ebeg, 1)

    old_core_start = "            if (use_dprkn8 .and. Omega == 0.0_dp) then"
    new_core_start = "            call system_clock(pc0)\n" + old_core_start
    assert old_core_start in txt, "missing use_dprkn8 branch"
    txt = txt.replace(old_core_start, new_core_start, 1)

    old_eend = "            ! compute final energy\n            call computer_energy(Y, Eend)"
    new_eend = (
        "            call system_clock(pc1); pt_integ_core = pt_integ_core + (pc1 - pc0)\n"
        "            ! compute final energy\n"
        "            call system_clock(pc0)\n"
        "            call computer_energy(Y, Eend)\n"
        "            call system_clock(pc1); pt_integ_energy = pt_integ_energy + (pc1 - pc0)"
    )
    assert old_eend in txt, "missing Eend"
    txt = txt.replace(old_eend, new_eend, 1)

    old_copy = (
        "                    pos(:, :) = pos_t(:, :)\n"
        "                    pos_old(:, :) = pos_t(:, :)\n"
        "                    vel_old(:, :) = vel_t(:, :)\n"
        "                    vel(:, :) = vel_t(:, :)"
    )
    new_copy = (
        "                    call system_clock(pc0)\n"
        + old_copy
        + "\n                    call system_clock(pc1); pt_integ_copy = pt_integ_copy + (pc1 - pc0)"
    )
    assert old_copy in txt, "missing pos/vel copy"
    txt = txt.replace(old_copy, new_copy, 1)

    # 3. Instrument integrator_find_orbtype (core vs moments2)
    old_ot = "    subroutine integrator_find_orbtype(type, moments, moments2, pos, vel) ! (BT)"
    new_ot = (
        old_ot
        + "\n        use perf_prof_mod, only: pt_orbtype_core, pt_orbtype_m2\n"
        + "        integer(kind=8) :: ot0, ot1, ot2"
    )
    assert old_ot in txt, "missing orbtype header"
    txt = txt.replace(old_ot, new_ot, 1)

    old_ot_body = "        !  Lx = y*Vz-z*Vy"
    new_ot_body = "        call system_clock(ot0)\n" + old_ot_body
    assert old_ot_body in txt, "missing Lx"
    txt = txt.replace(old_ot_body, new_ot_body, 1)

    old_ot_m2 = "        ! convert velocity to cylinderical  (anisotropy) (BT)"
    new_ot_m2 = "        call system_clock(ot1); pt_orbtype_core = pt_orbtype_core + (ot1 - ot0)\n" + old_ot_m2
    assert old_ot_m2 in txt, "missing moments2 start"
    txt = txt.replace(old_ot_m2, new_ot_m2, 1)

    old_ot_end = "        moments2(3) =  sd_vz\n\n    end subroutine integrator_find_orbtype"
    new_ot_end = (
        "        moments2(3) =  sd_vz\n"
        "        call system_clock(ot2); pt_orbtype_m2 = pt_orbtype_m2 + (ot2 - ot1)\n\n"
        "    end subroutine integrator_find_orbtype"
    )
    assert old_ot_end in txt, "missing orbtype end"
    txt = txt.replace(old_ot_end, new_ot_end, 1)

    # 4. Instrument high_level::run and stob
    old_run_use = "        use aperture_boxed, only: aperture_boxed_find, aperture_boxed_overlaps"
    new_run_use = (
        old_run_use
        + "\n        use perf_prof_mod, only: perf_prof_init, pt_reset, pt_qgrid, pt_project, pt_psf, pt_write, pt_hist_ap"
        + "\n        integer(kind=8) :: rc0, rc1"
    )
    assert old_run_use in txt, "missing run use"
    txt = txt.replace(old_run_use, new_run_use, 1)

    old_run_start = '        print *, "  ** Starting Orbit Calculations"'
    new_run_start = "        call perf_prof_init()\n" + old_run_start
    assert old_run_start in txt
    txt = txt.replace(old_run_start, new_run_start, 1)

    old_reset = "            call histogram_reset()\n            call qgrid_reset()"
    new_reset = (
        "            call system_clock(rc0)\n"
        + old_reset
        + "\n            call system_clock(rc1); pt_reset = pt_reset + (rc1 - rc0)"
    )
    assert old_reset in txt
    txt = txt.replace(old_reset, new_reset, 1)

    old_qg = "                call qgrid_store(pos(:, :), vel(:, :), type)"
    new_qg = (
        "                call system_clock(rc0)\n"
        + old_qg
        + "\n                call system_clock(rc1); pt_qgrid = pt_qgrid + (rc1 - rc0)"
    )
    assert old_qg in txt
    txt = txt.replace(old_qg, new_qg, 1)

    old_proj = "                    call project(type, pos, vel, proj, losvel, vel2d, done, first)"
    new_proj = (
        "                    call system_clock(rc0)\n"
        + old_proj
        + "\n                    call system_clock(rc1); pt_project = pt_project + (rc1 - rc0)"
    )
    assert old_proj in txt
    txt = txt.replace(old_proj, new_proj, 1)

    old_minmax = (
        "                        p_xmin = minval(proj(:, 1)); p_xmax = maxval(proj(:, 1))\n"
        "                        p_ymin = minval(proj(:, 2)); p_ymax = maxval(proj(:, 2))"
    )
    new_minmax = (
        "                        call system_clock(rc0)\n"
        + old_minmax
        + "\n                        call system_clock(rc1); pt_project = pt_project + (rc1 - rc0)"
    )
    assert old_minmax in txt
    txt = txt.replace(old_minmax, new_minmax, 1)

    old_psf = "                                call psf_gaussian(i, proj, vec_gauss)"
    new_psf = (
        "                                call system_clock(rc0)\n"
        + old_psf
        + "\n                                call system_clock(rc1); pt_psf = pt_psf + (rc1 - rc0)"
    )
    assert old_psf in txt
    txt = txt.replace(old_psf, new_psf, 1)

    old_h1 = "                                            call histogram_boxed_store_fused(ap, vec_gauss, losvel, vel2d)"
    new_h1 = (
        "                                            call system_clock(rc0)\n"
        + old_h1
        + "\n                                            call system_clock(rc1); pt_hist_ap(ap) = pt_hist_ap(ap) + (rc1 - rc0)"
    )
    assert old_h1 in txt
    txt = txt.replace(old_h1, new_h1, 1)

    old_h2 = "                                            call histogram_boxed_store_fused(ap, proj, losvel, vel2d)"
    new_h2 = (
        "                                            call system_clock(rc0)\n"
        + old_h2
        + "\n                                            call system_clock(rc1); pt_hist_ap(ap) = pt_hist_ap(ap) + (rc1 - rc0)"
    )
    assert old_h2 in txt
    txt = txt.replace(old_h2, new_h2, 1)

    old_wr = "            call output_write()"
    new_wr = (
        "            call system_clock(rc0)\n"
        + old_wr
        + "\n            call system_clock(rc1); pt_write = pt_write + (rc1 - rc0)"
    )
    assert old_wr in txt
    txt = txt.replace(old_wr, new_wr, 1)

    old_stob = "        call histogram_stop()"
    new_stob = "        call histogram_stop()\n        block\n            use perf_prof_mod, only: perf_prof_report\n            call perf_prof_report()\n        end block"
    assert old_stob in txt
    txt = txt.replace(old_stob, new_stob, 1)

    f_path.write_text(txt)


def _make_orblib_in(
    src_in: Path, start: int, count: int, sampling: int, psf_zero: bool
) -> str:
    """Rewrite 012_002 orblib{,box}.in cleanly using verified prompt tags."""
    lines = src_in.read_text().splitlines()
    out = []
    for line in lines:
        if "[points to sample" in line:
            out.append(f"{sampling}\t\t\t\t\t\t\t\t[points to sample for each orbit in the merid. plane]")
        elif "[starting orbit]" in line:
            out.append(f"{start}\t\t\t\t\t\t\t\t[starting orbit]")
        elif "[orbits to integrate" in line:
            out.append(f"{count}\t\t\t\t\t\t\t\t[orbits to integrate; -1 --> all orbits]")
        elif psf_zero and "[weight, sigma of comp 1 of kins psf" in line:
            tag = line.split("[", 1)[1]
            out.append(f"1.0 0.0\t\t\t\t\t\t\t[{tag}")
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def _prep_run_dir(rdir: Path, begin_name: str) -> None:
    if rdir.exists():
        shutil.rmtree(rdir)
    (rdir / "datfil").mkdir(parents=True)
    os.symlink(M012 / "infil", rdir / "infil")
    os.symlink(M012 / "interpolgrid_v3", rdir / "interpolgrid_v3")
    os.symlink(M012 / "datfil" / begin_name, rdir / "datfil" / begin_name)


def _parse_prof(stdout: str) -> dict:
    res: dict[str, float | int] = {}
    m = re.search(r"Time spent calculating\s*:\s*([0-9.Ee+-]+)", stdout)
    if m:
        res["total_cpu_s"] = float(m.group(1))
    m = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", stdout)
    if m:
        res["calls"] = int(m.group(1))
        res["nfcn"] = int(m.group(2))
        res["nstep"] = int(m.group(3))
        res["naccpt"] = int(m.group(4))
        res["nrejct"] = int(m.group(5))
    m = re.search(r"Number of times inside rmin:\s*(\d+)", stdout)
    if m:
        res["count_rmin"] = int(m.group(1))
    m = re.search(r"Number of times outside rmax:\s*(\d+)", stdout)
    if m:
        res["count_rmax"] = int(m.group(1))
    for k in (
        "RESET", "INTEG_CORE", "INTEG_COPY", "INTEG_ENERGY",
        "ORBTYPE_CORE", "ORBTYPE_M2", "QGRID", "PROJECT", "PSF", "WRITE",
    ):
        m = re.search(rf"PROF_{k}_S:\s*([0-9.Ee+-]+)", stdout)
        if m:
            res[k.lower() + "_s"] = float(m.group(1))
    hist_ap = {}
    for m in re.finditer(r"PROF_HIST_AP_\s*(\d+)_S:\s*([0-9.Ee+-]+)", stdout):
        hist_ap[int(m.group(1))] = float(m.group(2))
    res["hist_ap_s"] = hist_ap
    res["hist_total_s"] = sum(hist_ap.values())
    return res


_COPY_IGNORE = shutil.ignore_patterns(
    "cuter", "galahad-2.3", "hsl", "orbgen_partgen",
    "*.o", "*.mod", "orblib_new_mirror", "orblib_bar",
    "orbitstart", "orbitstart_bar", "triaxmass", "triaxmassbin", "sbh_probe",
)


def _copy_fort_src(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=_COPY_IGNORE)


def _build_and_run_micro(build_dir: Path) -> dict:
    """Compile and run standalone micro-benchmarks for ip_accel, NFW, qgrid, pow, tp_accel."""
    bench_src = build_dir / "bench_micro.f90"
    bench_src.write_text(r"""program bench_micro
    use numeric_kinds, only: dp, i4b
    use initial_parameters, only: iniparam, dm_profile_type, grav_const_km, xmbh, softl_km
    use interpolpot, only: ip_setup, ip_accel
    use triaxpotent, only: tp_accel
    implicit none

    integer(kind=8), parameter :: N_FORCE = 5000000_8
    integer(kind=8), parameter :: N_TP    = 20000_8
    integer(kind=8), parameter :: N_POW   = 20000000_8
    integer(kind=8), parameter :: N_QG    = 10000000_8
    integer(kind=8) :: c0, c1, rate, k
    real(kind=dp) :: xs(1024), ys(1024), zs(1024)
    real(kind=dp) :: ax, ay, az, sx, sy, sz, inv_r
    real(kind=dp) :: err_v(1024), fold_v(1024), acc
    real(kind=dp), parameter :: beta_pi = 0.04_dp
    real(kind=dp), parameter :: expo_pi = 1.0_dp/7.0_dp - 0.75_dp * beta_pi
    real(kind=dp), parameter :: expo_8  = 0.125_dp
    ! qgrid arrays
    real(kind=dp) :: q_lr2(41), q_tan2(21), q_tanp(21), q_r2(1024), q_th(1024), q_ph(1024)
    real(kind=dp) :: rmin_ln, inv_dlnr, val
    integer(kind=i4b) :: i, ir, ith, iph, ir2, ith2, iph2, lo, hi, mid, n_mis
    integer(kind=8) :: idx_sum
    real(kind=dp) :: r, th, ph

    call system_clock(count_rate=rate)
    inv_r = 1.0_dp / real(rate, dp)

    call iniparam()
    call ip_setup()

    ! Deterministic sample points across cluster radii [1", 1000"] in km
    do i = 1, 1024
        r = 10.0_dp**(11.9_dp + 3.0_dp * real(mod(i*997, 1024), dp) / 1024.0_dp)
        th = 1.57_dp * (real(mod(i*613, 1024), dp) + 0.5_dp) / 1024.0_dp
        ph = 1.57_dp * (real(mod(i*389, 1024), dp) + 0.5_dp) / 1024.0_dp
        xs(i) = r * sin(th) * cos(ph)
        ys(i) = r * sin(th) * sin(ph)
        zs(i) = r * cos(th)
        err_v(i) = 1.0e-4_dp + 0.9_dp * real(mod(i*251, 1024), dp) / 1024.0_dp
        fold_v(i) = 1.0e-4_dp + 0.5_dp * real(mod(i*503, 1024), dp) / 1024.0_dp
    end do

    ! 1. ip_accel WITH ghost NFW (dm_profile_type = 1)
    dm_profile_type = 1
    sx = 0.0_dp; sy = 0.0_dp; sz = 0.0_dp
    call system_clock(c0)
    do k = 1, N_FORCE
        i = int(iand(k - 1_8, 1023_8), i4b) + 1
        call ip_accel(xs(i), ys(i), zs(i), ax, ay, az)
        sx = sx + ax; sy = sy + ay; sz = sz + az
    end do
    call system_clock(c1)
    print '(A,F10.2,A,ES12.4)', 'MICRO_IP_ACCEL_NFW1_NS: ', &
        1.0e9_dp * real(c1 - c0, dp) * inv_r / real(N_FORCE, dp), ' sink=', sx+sy+sz

    ! 2. ip_accel WITHOUT ghost NFW (dm_profile_type = 0)
    dm_profile_type = 0
    sx = 0.0_dp; sy = 0.0_dp; sz = 0.0_dp
    call system_clock(c0)
    do k = 1, N_FORCE
        i = int(iand(k - 1_8, 1023_8), i4b) + 1
        call ip_accel(xs(i), ys(i), zs(i), ax, ay, az)
        sx = sx + ax; sy = sy + ay; sz = sz + az
    end do
    call system_clock(c1)
    print '(A,F10.2,A,ES12.4)', 'MICRO_IP_ACCEL_NFW0_NS: ', &
        1.0e9_dp * real(c1 - c0, dp) * inv_r / real(N_FORCE, dp), ' sink=', sx+sy+sz

    ! 3. tp_accel (exact MGE quadrature, closes Doc 13 R14)
    sx = 0.0_dp; sy = 0.0_dp; sz = 0.0_dp
    call system_clock(c0)
    do k = 1, N_TP
        i = int(iand(k - 1_8, 1023_8), i4b) + 1
        call tp_accel(xs(i), ys(i), zs(i), ax, ay, az)
        sx = sx + ax; sy = sy + ay; sz = sz + az
    end do
    call system_clock(c1)
    print '(A,F10.2,A,ES12.4)', 'MICRO_TP_ACCEL_NS: ', &
        1.0e9_dp * real(c1 - c0, dp) * inv_r / real(N_TP, dp), ' sink=', sx+sy+sz

    ! 4. pow() cost: DPRKN8 2x pow vs exp(log) vs DOP853 x**(1/8)
    acc = 0.0_dp
    call system_clock(c0)
    do k = 1, N_POW
        i = int(iand(k - 1_8, 1023_8), i4b) + 1
        acc = acc + 0.9_dp * (err_v(i)**(-expo_pi)) * (fold_v(i)**beta_pi)
    end do
    call system_clock(c1)
    print '(A,F10.2,A,ES12.4)', 'MICRO_POW_DPRKN8_NS: ', &
        1.0e9_dp * real(c1 - c0, dp) * inv_r / real(N_POW, dp), ' sink=', acc

    acc = 0.0_dp
    call system_clock(c0)
    do k = 1, N_POW
        i = int(iand(k - 1_8, 1023_8), i4b) + 1
        acc = acc + 0.9_dp * exp(-expo_pi * log(err_v(i)) + beta_pi * log(fold_v(i)))
    end do
    call system_clock(c1)
    print '(A,F10.2,A,ES12.4)', 'MICRO_EXPLOG_DPRKN8_NS: ', &
        1.0e9_dp * real(c1 - c0, dp) * inv_r / real(N_POW, dp), ' sink=', acc

    acc = 0.0_dp
    call system_clock(c0)
    do k = 1, N_POW
        i = int(iand(k - 1_8, 1023_8), i4b) + 1
        acc = acc + 0.9_dp * (err_v(i)**(-expo_8))
    end do
    call system_clock(c1)
    print '(A,F10.2,A,ES12.4)', 'MICRO_POW_DOP853_NS: ', &
        1.0e9_dp * real(c1 - c0, dp) * inv_r / real(N_POW, dp), ' sink=', acc

    ! 5. qgrid lookup: external hunt vs inline binary search vs O(1) log+fixup
    do i = 2, 40
        q_lr2(i) = (10.0_dp**(11.4_dp + 3.9_dp * real(i - 1, dp) / 40.0_dp))**2
    end do
    q_lr2(1) = 0.0_dp; q_lr2(41) = 1.0e40_dp
    do i = 2, 20
        q_tan2(i) = tan(1.5707963267948966_dp * real(i - 1, dp) / 20.0_dp)**2
        q_tanp(i) = tan(1.5707963267948966_dp * real(i - 1, dp) / 20.0_dp)
    end do
    q_tan2(1) = 0.0_dp; q_tan2(21) = 1.0e40_dp
    q_tanp(1) = 0.0_dp; q_tanp(21) = 1.0e40_dp
    rmin_ln = log(q_lr2(2))
    inv_dlnr = 1.0_dp / (log(q_lr2(3)) - log(q_lr2(2)))

    do i = 1, 1024
        q_r2(i) = xs(i)**2 + ys(i)**2 + zs(i)**2
        q_th(i) = (xs(i)**2 + ys(i)**2) / (zs(i)**2)
        q_ph(i) = abs(ys(i)) / abs(xs(i))
    end do

    ! Verify exact equality first
    n_mis = 0
    ir = 1; ith = 1; iph = 1
    do i = 1, 1024
        call hunt(q_lr2(2:40), 39, q_r2(i), ir)
        call hunt(q_tan2(2:20), 19, q_th(i), ith)
        call hunt(q_tanp(2:20), 19, q_ph(i), iph)
        ! inline binary search
        lo = 0; hi = 40
        do while (hi - lo > 1)
            mid = ishft(lo + hi, -1)
            if (q_r2(i) >= q_lr2(mid + 1)) then
                lo = mid
            else
                hi = mid
            end if
        end do
        ir2 = lo
        lo = 0; hi = 20
        do while (hi - lo > 1)
            mid = ishft(lo + hi, -1)
            if (q_th(i) >= q_tan2(mid + 1)) then
                lo = mid
            else
                hi = mid
            end if
        end do
        ith2 = lo
        lo = 0; hi = 20
        do while (hi - lo > 1)
            mid = ishft(lo + hi, -1)
            if (q_ph(i) >= q_tanp(mid + 1)) then
                lo = mid
            else
                hi = mid
            end if
        end do
        iph2 = lo
        if (ir /= ir2 .or. ith /= ith2 .or. iph /= iph2) n_mis = n_mis + 1
    end do
    print '(A,I6)', 'MICRO_QGRID_MISMATCHES: ', n_mis

    idx_sum = 0_8; ir = 1; ith = 1; iph = 1
    call system_clock(c0)
    do k = 1, N_QG
        i = int(iand(k - 1_8, 1023_8), i4b) + 1
        call hunt(q_lr2(2:40), 39, q_r2(i), ir)
        call hunt(q_tan2(2:20), 19, q_th(i), ith)
        call hunt(q_tanp(2:20), 19, q_ph(i), iph)
        idx_sum = idx_sum + ir + ith + iph
    end do
    call system_clock(c1)
    print '(A,F10.2,A,I14)', 'MICRO_QGRID_HUNT_NS: ', &
        1.0e9_dp * real(c1 - c0, dp) * inv_r / real(N_QG, dp), ' sink=', idx_sum

    idx_sum = 0_8
    call system_clock(c0)
    do k = 1, N_QG
        i = int(iand(k - 1_8, 1023_8), i4b) + 1
        lo = 0; hi = 40
        do while (hi - lo > 1)
            mid = ishft(lo + hi, -1)
            if (q_r2(i) >= q_lr2(mid + 1)) then; lo = mid; else; hi = mid; end if
        end do
        ir2 = lo
        lo = 0; hi = 20
        do while (hi - lo > 1)
            mid = ishft(lo + hi, -1)
            if (q_th(i) >= q_tan2(mid + 1)) then; lo = mid; else; hi = mid; end if
        end do
        ith2 = lo
        lo = 0; hi = 20
        do while (hi - lo > 1)
            mid = ishft(lo + hi, -1)
            if (q_ph(i) >= q_tanp(mid + 1)) then; lo = mid; else; hi = mid; end if
        end do
        iph2 = lo
        idx_sum = idx_sum + ir2 + ith2 + iph2
    end do
    call system_clock(c1)
    print '(A,F10.2,A,I14)', 'MICRO_QGRID_BSEARCH_NS: ', &
        1.0e9_dp * real(c1 - c0, dp) * inv_r / real(N_QG, dp), ' sink=', idx_sum

    idx_sum = 0_8
    call system_clock(c0)
    do k = 1, N_QG
        i = int(iand(k - 1_8, 1023_8), i4b) + 1
        val = (log(q_r2(i)) - rmin_ln) * inv_dlnr
        ir2 = min(max(int(floor(val)) + 1, 0), 39)
        if (ir2 > 0 .and. q_r2(i) < q_lr2(ir2 + 1)) ir2 = ir2 - 1
        if (ir2 < 39 .and. q_r2(i) >= q_lr2(ir2 + 2)) ir2 = ir2 + 1
        lo = 0; hi = 20
        do while (hi - lo > 1)
            mid = ishft(lo + hi, -1)
            if (q_th(i) >= q_tan2(mid + 1)) then; lo = mid; else; hi = mid; end if
        end do
        ith2 = lo
        lo = 0; hi = 20
        do while (hi - lo > 1)
            mid = ishft(lo + hi, -1)
            if (q_ph(i) >= q_tanp(mid + 1)) then; lo = mid; else; hi = mid; end if
        end do
        iph2 = lo
        idx_sum = idx_sum + ir2 + ith2 + iph2
    end do
    call system_clock(c1)
    print '(A,F10.2,A,I14)', 'MICRO_QGRID_LOG_NS: ', &
        1.0e9_dp * real(c1 - c0, dp) * inv_r / real(N_QG, dp), ' sink=', idx_sum
end program bench_micro
""")
    flags = "-ffast-math -O3 -march=native -fomit-frame-pointer -m64 -funroll-loops -flto -std=legacy"
    mge_srcs = (
        "ran1_nr.f sub/numeric_kinds_f.f90 sub/dqxgs.f sub/ellipint.f90 "
        "iniparam_f.f90 triaxpotent.f90 dmpotent.f90 interpolpotent.f90 "
        "sub/specfunc_beta.f90 sub/numrec_arloc.f"
    )
    cmd = f"gfortran {flags} {mge_srcs} bench_micro.f90 -o bench_micro"
    subprocess.run(cmd, cwd=build_dir, shell=True, check=True)
    mdir = WORK / "micro_run"
    _prep_run_dir(mdir, "begin.dat")
    p = subprocess.run(
        [str(build_dir / "bench_micro")],
        cwd=mdir,
        input="infil/parameters_pot.in\n",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )
    print(p.stdout, flush=True)
    out = {}
    for m in re.finditer(r"(MICRO_[A-Z0-9_]+):\s*([0-9.Ee+-]+)", p.stdout):
        out[m.group(1)] = float(m.group(2))
    return out


def _test_compiler_flags(src_copy: Path) -> list[dict]:
    """Compare compiler & flag variants (gfortran + Intel ifx/ifort) on E15 Box (5 bundles)."""
    variants = [
        ("gfort_prod", "gfortran", "-ffast-math -O3 -march=native -fomit-frame-pointer -m64 -funroll-loops -flto -std=legacy"),
        ("gfort_avx512", "gfortran", "-ffast-math -O3 -march=native -mprefer-vector-width=512 -fomit-frame-pointer -m64 -funroll-loops -flto -std=legacy"),
        ("gfort_ieee", "gfortran", "-O3 -march=native -fomit-frame-pointer -m64 -funroll-loops -flto -std=legacy"),
        ("ifx_znver4_fast", "/opt/intel/oneapi/2025.3/bin/ifx", "-O3 -march=znver4 -ipo -fp-model=fast=2 -qopt-zmm-usage=high"),
        ("ifx_avx2_fast", "/opt/intel/oneapi/2025.3/bin/ifx", "-O3 -march=core-avx2 -ipo -fp-model=fast=2"),
        ("ifx_znver4_prec", "/opt/intel/oneapi/2025.3/bin/ifx", "-O3 -march=znver4 -ipo -fp-model=precise"),
        ("ifort_avx2_fast", "/opt/intel/oneapi/2024.0/bin/ifort", "-O3 -march=core-avx2 -ipo -fp-model=fast=2"),
    ]
    start = (15 - 1) * PER_SHELL + (I2_MID - 1) * 20 + 1
    in_txt = _make_orblib_in(M012 / "infil/orblibbox.in", start, 5, 50000, psf_zero=True)
    mge_srcs = (
        "ran1_nr.f sub/numeric_kinds_f.f90 sub/dqxgs.f sub/ellipint.f90 "
        "iniparam_f.f90 triaxpotent.f90 dmpotent.f90 interpolpotent.f90 "
        "sub/specfunc_beta.f90 sub/numrec_arloc.f sub/dop853.f "
        "dprkn_integrators.f90 orblib_f_new_mirror.f90 orblibprogram.f90"
    )
    rows = []
    for name, comp, flg in variants:
        fdir = ROOT / f"build_flg_{name}"
        _copy_fort_src(src_copy, fdir)
        exe = fdir / "orblib_new_mirror"
        env_b = os.environ.copy()
        if "oneapi" in comp:
            # Ensure Intel runtime libs are on LD_LIBRARY_PATH
            lib_dirs = [
                "/opt/intel/oneapi/2025.3/lib",
                "/opt/intel/oneapi/compiler/2025.3/lib",
                "/opt/intel/oneapi/2024.0/lib",
            ]
            env_b["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([env_b["LD_LIBRARY_PATH"]] if env_b.get("LD_LIBRARY_PATH") else []))
        cmd = f"{comp} {flg} {mge_srcs} -o orblib_new_mirror"
        p_b = subprocess.run(cmd, cwd=fdir, env=env_b, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p_b.returncode != 0:
            print(f"  [Flags {name:12s}] BUILD FAILED: {p_b.stdout[-400:]}", flush=True)
            rows.append({"flags_name": name, "compiler": comp, "flags": flg, "build_error": p_b.stdout[-400:]})
            shutil.rmtree(fdir, ignore_errors=True)
            continue
        for integ in ("dop853", "dprkn8"):
            rdir = WORK / f"flg_{name}_{integ}"
            _prep_run_dir(rdir, "beginbox.dat")
            env = env_b.copy()
            env["DYNAMITE_INTEGRATOR"] = integ
            env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
            t0 = time.perf_counter()
            p = subprocess.run([str(exe)], cwd=rdir, env=env, input=in_txt, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
            wall = time.perf_counter() - t0
            st = _parse_prof(p.stdout)
            rows.append({"flags_name": name, "compiler": comp, "flags": flg, "integrator": integ, "wall_s": wall, **st})
            print(f"  [Flags {name:12s} {integ:6s}] cpu={st.get('total_cpu_s', 0):.2f}s wall={wall:.2f}s nfcn={st.get('nfcn', 0)}", flush=True)
            shutil.rmtree(rdir, ignore_errors=True)
        shutil.rmtree(fdir, ignore_errors=True)
    return rows


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    _copy_fort_src(SRC_FORT, BUILD)
    _patch_instrumented_orblib(BUILD)

    print("=== Building instrumented orblib_new_mirror ===", flush=True)
    subprocess.run("make clean && make orblib_new_mirror", cwd=BUILD, shell=True, check=True)
    exe = BUILD / "orblib_new_mirror"

    print("\n=== Running standalone Fortran micro-benchmarks ===", flush=True)
    micro = _build_and_run_micro(BUILD)

    print("\n=== Running instrumented shell profiles (012_002, E05/E15/E25, tube & box) ===", flush=True)
    configs = [
        ("v1_s50k_dop853", "dop853", 50000, False),
        ("v1_s50k_dprkn8", "dprkn8", 50000, False),
        ("v3_s50k_dop853", "dop853", 50000, True),
        ("v3_s50k_dprkn8", "dprkn8", 50000, True),
        ("v3_s25k_dop853", "dop853", 25000, True),
        ("v3_s25k_dprkn8", "dprkn8", 25000, True),
    ]
    profiles = []
    for fam, bfile in (("orblib", "begin.dat"), ("orblibbox", "beginbox.dat")):
        for e in SHELLS:
            start = (e - 1) * PER_SHELL + (I2_MID - 1) * 20 + 1
            for cname, integ, samp, psf0 in configs:
                rdir = WORK / f"{fam}_E{e:02d}_{cname}"
                _prep_run_dir(rdir, bfile)
                in_txt = _make_orblib_in(M012 / "infil" / f"{fam}.in", start, NB, samp, psf_zero=psf0)
                env = os.environ.copy()
                env["DYNAMITE_INTEGRATOR"] = integ
                env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
                t0 = time.perf_counter()
                p = subprocess.run([str(exe)], cwd=rdir, env=env, input=in_txt, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
                wall = time.perf_counter() - t0
                st = _parse_prof(p.stdout)
                row = {"fam": fam, "shell": e, "config": cname, "integrator": integ,
                       "sampling": samp, "psf_zero": psf0, "wall_s": wall, **st}
                profiles.append(row)
                print(
                    f"  [{fam:9s} E{e:02d} {cname:15s}] cpu={st.get('total_cpu_s',0):6.2f}s "
                    f"core={st.get('integ_core_s',0):5.2f}s copy={st.get('integ_copy_s',0):4.2f}s "
                    f"ot={st.get('orbtype_core_s',0)+st.get('orbtype_m2_s',0):4.2f}s(m2={st.get('orbtype_m2_s',0):4.2f}) "
                    f"qg={st.get('qgrid_s',0):4.2f}s proj={st.get('project_s',0):4.2f}s "
                    f"psf={st.get('psf_s',0):4.2f}s hist={st.get('hist_total_s',0):5.2f}s "
                    f"wr={st.get('write_s',0):4.2f}s nfcn={st.get('nfcn',0):10d}",
                    flush=True,
                )
                shutil.rmtree(rdir, ignore_errors=True)

    print("\n=== Running compiler-flag comparison on E15 Box ===", flush=True)
    flag_rows = _test_compiler_flags(SRC_FORT)

    out_path = RES / "fortran_profile.json"
    out_path.write_text(json.dumps({"micro": micro, "profiles": profiles, "flags": flag_rows}, indent=2) + "\n")
    shutil.rmtree(WORK, ignore_errors=True)
    shutil.rmtree(BUILD, ignore_errors=True)
    print(f"FORTRAN_PROFILE_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
