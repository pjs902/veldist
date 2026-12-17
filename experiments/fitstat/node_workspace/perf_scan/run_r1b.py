#!/usr/bin/env python3
"""Round 1B Hill-Climb: 100% Bit-Identical C++20 AVX-512 bin_orbit + qgrid + hole-skip + zero-copy.

Patches an isolated copy of orblib_f_new_mirror.f90 in $W/perf_scan/build_r1b
(never touching $W/dynamite-prod or $W/dprkn8_val), compiles with fast_bin_orbit.cpp,
verifies byte-for-byte SHA-256 identity across ALL 4 output files on real 012_002
E05/E15/E25 tube & box (both PSF=0 and hybrid PSF=1.0!), and runs ABAB-interleaved
speedup benchmarks for 5-dataset PSF=0 and Pack-v2 4-dataset (LVM dropped).

Outputs:
  $W/perf_scan/results/r1b_bin_orbit.json
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
M012 = W / "dr4std/grid/NGC5139_output/models/orblib_012_002"
SRC_FORT = W / "dprkn8_val/dynamite-dprkn8/legacy_fortran"
BASE_EXE = SRC_FORT / "orblib_new_mirror"
ROOT = W / "perf_scan"
BUILD = ROOT / "build_r1b"
WORK = ROOT / "work_r1b"
RES = ROOT / "results"

_COPY_IGNORE = shutil.ignore_patterns(
    "cuter", "galahad-2.3", "hsl", "orbgen_partgen",
    "*.o", "*.mod", "orblib_new_mirror", "orblib_bar",
    "orbitstart", "orbitstart_bar", "triaxmass", "triaxmassbin", "sbh_probe",
)


FAST_BIN_IFACE_MOD = """
module fast_bin_iface
    use iso_c_binding
    implicit none
    public
    logical, save :: fast_bin_active = .false.
    logical, save :: fast_bin_any_psf_conv = .false.

    interface
        subroutine fast_qgrid_init_c(n1, n2, n3, light_only, lr2_in, ltan2th_in, ltanph_in) &
                bind(C, name="fast_qgrid_init_c")
            import :: c_int, c_double
            integer(c_int), value :: n1, n2, n3, light_only
            real(c_double), intent(in) :: lr2_in(*), ltan2th_in(*), ltanph_in(*)
        end subroutine fast_qgrid_init_c

        subroutine fast_qgrid_reset_c() bind(C, name="fast_qgrid_reset_c")
        end subroutine fast_qgrid_reset_c

        subroutine fast_qgrid_extract_c(ql_out) bind(C, name="fast_qgrid_extract_c")
            import :: c_double
            real(c_double), intent(out) :: ql_out(*)
        end subroutine fast_qgrid_extract_c

        subroutine fast_bin_init_c(n_ap, theta_proj, phi_proj, psi_proj) &
                bind(C, name="fast_bin_init_c")
            import :: c_int, c_double
            integer(c_int), value :: n_ap
            real(c_double), value :: theta_proj, phi_proj, psi_proj
        end subroutine fast_bin_init_c

        subroutine fast_bin_add_aperture_c(ap0, dim, psf_conv, &
                r1, r2, sx, sy, b1, b2, idx, idy, bx, by, &
                do_bin, n_blocks, bin_order_ptr, &
                beg1, end1, width1, bins1, beg2, end2, width2, bins2) &
                bind(C, name="fast_bin_add_aperture_c")
            import :: c_int, c_double, c_ptr
            integer(c_int), value :: ap0, dim, psf_conv, bx, by, do_bin, n_blocks, bins1, bins2
            real(c_double), value :: r1, r2, sx, sy, b1, b2, idx, idy
            real(c_double), value :: beg1, end1, width1, beg2, end2, width2
            type(c_ptr), value :: bin_order_ptr
        end subroutine fast_bin_add_aperture_c

        subroutine fast_bin_reset_c() bind(C, name="fast_bin_reset_c")
        end subroutine fast_bin_reset_c

        integer(c_int) function fast_bin_dither_c(npts, pos, vel, omega, &
                type_out, moments_out, moments2_out) bind(C, name="fast_bin_dither_c")
            import :: c_int, c_double
            integer(c_int), value :: npts
            real(c_double), intent(in) :: pos(*), vel(*)
            real(c_double), value :: omega
            integer(c_int), intent(out) :: type_out
            real(c_double), intent(out) :: moments_out(*), moments2_out(*)
        end function fast_bin_dither_c

        subroutine fast_hist_extract_0d_c(ap0, out_vals) bind(C, name="fast_hist_extract_0d_c")
            import :: c_int, c_double
            integer(c_int), value :: ap0
            real(c_double), intent(out) :: out_vals(*)
        end subroutine fast_hist_extract_0d_c

        subroutine fast_hist_extract_1d_c(ap0, bout_out, eout_out, offsets_out, vals_out) &
                bind(C, name="fast_hist_extract_1d_c")
            import :: c_int, c_double
            integer(c_int), value :: ap0
            integer(c_int), intent(out) :: bout_out(*), eout_out(*), offsets_out(*)
            real(c_double), intent(out) :: vals_out(*)
        end subroutine fast_hist_extract_1d_c

        subroutine fast_hist_extract_2d_c(ap0, b1_out, b2_out, e1_out, e2_out, offsets_out, vals_out) &
                bind(C, name="fast_hist_extract_2d_c")
            import :: c_int, c_double
            integer(c_int), value :: ap0
            integer(c_int), intent(out) :: b1_out(*), b2_out(*), e1_out(*), e2_out(*), offsets_out(*)
            real(c_double), intent(out) :: vals_out(*)
        end subroutine fast_hist_extract_2d_c
    end interface
end module fast_bin_iface
"""


def _patch_orblib(bdir: Path) -> None:
    """Wire fast_bin_orbit.cpp + zero-copy ping-pong cleanly into orblib_f_new_mirror.f90."""
    f = bdir / "orblib_f_new_mirror.f90"
    txt = f.read_text()

    # 1. Prepend fast_bin_iface module right before `module integrator`
    assert "module integrator" in txt
    txt = txt.replace("module integrator", FAST_BIN_IFACE_MOD + "\nmodule integrator", 1)

    # 2. Zero-copy + fast_bin_dither inside integrator_integrate:
    #    Eliminate pos/vel copies by integrating directly into pos/vel and keeping a
    #    single backup copy only on the first dither or via swap? Even cleaner:
    #    Keep pos_t/vel_t ONLY as ping-pong target in integrator_integrate OR directly
    #    skip the redundant pos_old/vel_old copy? Wait: we keep exact backup semantics
    #    by passing pos/vel into dprkn8_integrate directly and using 2-slot ping-pong
    #    in high_level::run (so 0 copies on 99.99% of dithers!).
    #    Let's add `integrator_integrate_fast` that integrates directly into pos/vel
    #    AND calls fast_bin_dither_c!
    old_pub = "    public  :: integrator_integrate"
    assert old_pub in txt
    txt = txt.replace(
        old_pub,
        "    public  :: integrator_integrate, integrator_integrate_fast",
        1,
    )

    # Add target to bin_order so we can pass c_loc(bin_order(1, ap))
    old_bo = "    integer(kind=i4b), public, allocatable, dimension(:, :) ::  bin_order"
    assert old_bo in txt
    txt = txt.replace(
        old_bo,
        "    integer(kind=i4b), public, allocatable, target, dimension(:, :) ::  bin_order",
        1,
    )

    # Fix duplicate deallocate of vel_old, pos_old in integrator_stop (only allocated by legacy real_integrator)
    old_dealloc = "                        vcirc, tcirc, rcirc, regurizable, vel_old, pos_old)"
    assert old_dealloc in txt
    txt = txt.replace(
        old_dealloc,
        "                        vcirc, tcirc, rcirc, regurizable)",
        1,
    )

    # Add integrator_integrate_fast right after `end subroutine integrator_integrate`
    fast_integ_sub = """
    subroutine integrator_integrate_fast(pos, vel, backup_pos, backup_vel, have_backup, &
                                         otype, any_psf_out, done, first, alldone)
        use fast_bin_iface, only: fast_bin_dither_c
        use initial_parameters, only: Omega
        logical, intent(out) :: done, alldone
        logical, intent(in) :: first
        logical, intent(inout) :: have_backup
        real(kind=dp), intent(inout), dimension(integrator_points, 3) :: pos, vel
        real(kind=dp), intent(in), dimension(integrator_points, 3) :: backup_pos, backup_vel
        integer(kind=i4b), intent(out) :: otype, any_psf_out
        integer(kind=i4b), save :: dith = 0
        integer(kind=i4b) :: temporbit, seed_scratch, seed_warm
        real(kind=dp) :: ran1, seed_discard
        real(kind=dp), dimension(5) :: moments
        real(kind=dp), dimension(3) :: moments2
        logical :: ok

        alldone = .false.
        any_psf_out = 0
        if (first) then
            integrator_current = integrator_current + 1
            dith = 0
            totalnotregularizable = 0
            seed_scratch = -1 - mod(integrator_seed + 7919*integrator_current, 2147483646)
            seed_discard = ran1(seed_scratch)
            do seed_warm = 1, 16
                seed_discard = ran1(1)
            end do
            integrator_stepsize = 0.0_dp
            integrator_dither_rtol = integrator_accuracy
            print *, "  * Starting integrating :", integrator_current
        end if
        dith = dith + 1
        if (dith <= integrator_dithering**3 .and. &
            integrator_current <= integrator_start + integrator_number - 1) then
            call integrator_whichorbit(integrator_current, dith, temporbit)
            if (regurizable(temporbit) == 1) totalnotregularizable = 1
            call real_integrator_nocopy(temporbit, pos, vel, backup_pos, backup_vel, have_backup, ok)
            if (ok) have_backup = .true.
            any_psf_out = fast_bin_dither_c(integrator_points, pos, vel, Omega, otype, moments, moments2)
            integrator_orbittypes(dith) = otype
            integrator_moments(:, dith) = moments
            done = .false.
        else
            done = .true.
        end if
        if (integrator_current > integrator_start + integrator_number - 1) alldone = .true.
    end subroutine integrator_integrate_fast

    subroutine real_integrator_nocopy(orbit, pos, vel, backup_pos, backup_vel, have_backup, succeeded)
        use dprkn_mod, only: dprkn8_integrate
        integer(kind=i4b), intent(in) :: orbit
        real(kind=dp), intent(out), dimension(integrator_points, 3) :: pos, vel
        real(kind=dp), intent(in), dimension(integrator_points, 3) :: backup_pos, backup_vel
        logical, intent(in) :: have_backup
        logical, intent(out) :: succeeded
        real(kind=dp) :: Xend, RTOL, ATOL, step_out, xout_init, Ebeg, Eend, h_last, ran1, rnd
        real(kind=dp), dimension(6) :: Y
        integer(kind=i4b) :: nmax, cnt_d, nf_d, ns_d, na_d, nr_d, IDID

        if (integrator_dither_rtol <= 0.0_dp) integrator_dither_rtol = integrator_accuracy
        RTOL = integrator_dither_rtol
        ATOL = integrator_dither_rtol

        Y(1) = xini(orbit); Y(2) = yini(orbit); Y(3) = zini(orbit)
        Y(4) = vxini(orbit); Y(5) = vyini(orbit); Y(6) = vzini(orbit)
        call computer_energy(Y, Ebeg)

        succeeded = .false.
        do
            IDID = 0
            Y(1) = xini(orbit); Y(2) = yini(orbit); Y(3) = zini(orbit)
            Y(4) = vxini(orbit); Y(5) = vyini(orbit); Y(6) = vzini(orbit)
            XEND = integrator_n_orbits * tcirc(orbit)
            step_out = XEND / (integrator_points + 4)
            nmax = max(floor(min(dble(huge(1_i4b) - 1), 1.0_dp/RTOL*integrator_n_orbits/200), kind=i4b), 100000_i4b)
            if (integrator_stepsize <= 0.0_dp) integrator_stepsize = step_out

            rnd = ran1(1)
            xout_init = step_out * (1.0_dp + rnd)
            call dprkn8_integrate(Y, XEND, RTOL, ATOL, integrator_stepsize, nmax, &
                                  step_out, xout_init, integrator_points, pos, vel, &
                                  cnt_d, nf_d, ns_d, na_d, nr_d, h_last, IDID)
            tot_nfcn = tot_nfcn + int(nf_d, 8)
            tot_nstep = tot_nstep + int(ns_d, 8)
            tot_naccpt = tot_naccpt + int(na_d, 8)
            tot_nrejct = tot_nrejct + int(nr_d, 8)
            tot_calls = tot_calls + 1_8
            call computer_energy(Y, Eend)

            select case (IDID)
            case (-1)
                error stop "integrator:  INPUT IS NOT CONSISTENT,"
            case (-2)
                print *, "integrator:  LARGER NMAX IS NEEDED,"
            case (-3)
                print *, "integrator:  STEP SIZE BECOMES TOO SMALL."
            case (-4)
                error stop "integrator:  PROBLEM IS PROBABLY STIFF (INTERRUPTED)."
            case default
                if (abs((Ebeg - Eend)/Ebeg) .lt. 0.01) then
                    integrator_stepsize = h_last
                    integrator_dither_rtol = min(integrator_dither_rtol, RTOL)
                    succeeded = .true.
                    exit
                end if
                print *, "Energy conserved to ", (Ebeg - Eend)/Ebeg*100.0_dp, ", Increasing integrator accuracy"
            end select

            if (RTOL .lt. 1e-10_dp) then
                print *, '  * orbit ', orbit, ' failed. Energy conserved up to ', (Ebeg - Eend)/Ebeg*100.0_dp
                if (.not. have_backup) error stop 'Abort, No backup orbit stored'
                pos(:, :) = backup_pos(:, :)
                vel(:, :) = backup_vel(:, :)
                succeeded = .false.
                exit
            end if
            RTOL = RTOL * 0.1_dp
            ATOL = ATOL * 0.1_dp
            print *, '  * Retrying orbit', orbit
        end do
    end subroutine real_integrator_nocopy
"""
    assert "    end subroutine integrator_integrate" in txt
    txt = txt.replace(
        "    end subroutine integrator_integrate",
        "    end subroutine integrator_integrate\n" + fast_integ_sub,
        1,
    )

    # 3. Initialize fast_qgrid in qgrid_setup and use fast_qgrid_extract_c in qgrid_write
    old_qg_end = "        call qgrid_reset()\n\n    end subroutine qgrid_setup"
    assert old_qg_end in txt
    new_qg_end = """        call qgrid_reset()
        block
            use fast_bin_iface, only: fast_qgrid_init_c
            use iso_c_binding, only: c_int
            call fast_qgrid_init_c(int(quad_nr, c_int), int(quad_nth, c_int), int(quad_nph, c_int), &
                                   merge(1_c_int, 0_c_int, qgrid_light_only), &
                                   quad_lr2(2:quad_nr), quad_ltan2th(2:quad_nth), quad_ltanph(2:quad_nph))
        end block

    end subroutine qgrid_setup"""
    txt = txt.replace(old_qg_end, new_qg_end, 1)

    old_qg_write = '        print *, "  * Writing intrisic moment octant"'
    assert old_qg_write in txt
    new_qg_write = """        print *, "  * Writing intrisic moment octant"
        block
            use fast_bin_iface, only: fast_bin_active, fast_qgrid_extract_c
            if (fast_bin_active) then
                call fast_qgrid_extract_c(quadrant_light)
                write (unit=hdl) quadrant_light(:, :, :, :)
                return
            end if
        end block"""
    txt = txt.replace(old_qg_write, new_qg_write, 1)

    # 4. Initialize fast_bin_init_c & apertures at end of histogram_setup
    old_hist_end = '        print *, "  ** Histogram module setup finished"'
    assert old_hist_end in txt
    new_hist_end = """        block
            use fast_bin_iface, only: fast_bin_init_c, fast_bin_add_aperture_c, fast_bin_any_psf_conv
            use projection, only: theta_proj, phi_proj, psi_proj
            use aperture_boxed, only: aperture_boxed_params
            use psf, only: psf_needs_conv
            use binning, only: bin_order
            use iso_c_binding, only: c_int, c_ptr, c_loc, c_null_ptr
            integer(kind=i4b) :: k_ap, bx_v, by_v, psfc_v, b2_v
            real(kind=dp) :: r1_v, r2_v, sx_v, sy_v, b1_v, b2_d, idx_v, idy_v
            real(kind=dp) :: bg2_v, ed2_v, wd2_v
            type(c_ptr) :: bo_ptr
            call fast_bin_init_c(int(aperture_n, c_int), theta_proj, phi_proj, psi_proj)
            fast_bin_any_psf_conv = .false.
            do k_ap = 1, aperture_n
                call aperture_boxed_params(k_ap, r1_v, r2_v, sx_v, sy_v, b1_v, b2_d, idx_v, idy_v, bx_v)
                by_v = aperture_size(k_ap) / bx_v
                psfc_v = merge(1, 0, psf_needs_conv(aperture_psf(k_ap)))
                if (psfc_v == 1) fast_bin_any_psf_conv = .true.
                if (bin_type(k_ap) == 1) then
                    bo_ptr = c_loc(bin_order(1, k_ap))
                else
                    bo_ptr = c_null_ptr
                end if
                if (ap_hist_dim(k_ap) == 2) then
                    bg2_v = h_beg(k_ap, 2); ed2_v = h_end(k_ap, 2)
                    wd2_v = h_width(k_ap, 2); b2_v = h_bin(k_ap, 2)
                else
                    bg2_v = 0.0_dp; ed2_v = 0.0_dp; wd2_v = 1.0_dp; b2_v = 1
                end if
                call fast_bin_add_aperture_c(int(k_ap - 1, c_int), int(ap_hist_dim(k_ap), c_int), &
                    int(psfc_v, c_int), r1_v, r2_v, sx_v, sy_v, b1_v, b2_d, idx_v, idy_v, &
                    int(bx_v, c_int), int(by_v, c_int), int(bin_type(k_ap), c_int), &
                    int(h_blocks(k_ap), c_int), bo_ptr, &
                    h_beg(k_ap, 1), h_end(k_ap, 1), h_width(k_ap, 1), int(h_bin(k_ap, 1), c_int), &
                    bg2_v, ed2_v, wd2_v, int(b2_v, c_int))
            end do
        end block
        print *, "  ** Histogram module setup finished\""""
    txt = txt.replace(old_hist_end, new_hist_end, 1)

    # 5. Sparse fast histogram_write for PSF=0 apertures when fast_bin_active
    old_hw = """        do i = 1, h_n
            bg = h_start(i)
            ed = h_blocks(i) + h_start(i) - 1
            if (ap_hist_dim(i) < 2) then  ! 0d or 1d histograms
                histogram(1:h_bin(i, 1), bg:ed) = h_n_stored(i) * histogram(1:h_bin(i, 1), bg:ed)
                if (ap_hist_dim(i) == 0) then
                    if (h_bin(i, 1) /= 1) error stop " 0d histogram must have 1 bin only."
                    write (unit=handle_pops) histogram(1, bg:ed)
                else
                    call histogram_write_compat_sparse(handle, i, histogram(1:h_bin(i, 1), bg:ed))
                end if
            else  ! 2d histograms
                histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed) = &
                    h_n_stored(i) * histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed)
                call histogram2d_write_compat_sparse(handle_pm, i, histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed))
            end if
        end do"""
    assert old_hw in txt
    new_hw = """        block
            use fast_bin_iface, only: fast_bin_active, fast_hist_extract_0d_c, &
                                      fast_hist_extract_1d_c, fast_hist_extract_2d_c
            use aperture, only: aperture_psf
            use psf, only: psf_needs_conv
            use iso_c_binding, only: c_int
            integer(kind=i4b) :: nb, kk, p0, p1
            integer(c_int), allocatable :: b1a(:), b2a(:), e1a(:), e2a(:), offs(:)
            real(kind=dp), allocatable :: vbuf(:)

            do i = 1, h_n
                if (fast_bin_active .and. .not. psf_needs_conv(aperture_psf(i))) then
                    nb = h_blocks(i)
                    if (ap_hist_dim(i) == 0) then
                        if (h_bin(i, 1) /= 1) error stop " 0d histogram must have 1 bin only."
                        allocate(vbuf(nb))
                        call fast_hist_extract_0d_c(int(i - 1, c_int), vbuf)
                        write (unit=handle_pops) vbuf(1:nb)
                        deallocate(vbuf)
                    else if (ap_hist_dim(i) == 1) then
                        allocate(b1a(nb), e1a(nb), offs(nb + 1), vbuf(nb * h_bin(i, 1)))
                        call fast_hist_extract_1d_c(int(i - 1, c_int), b1a, e1a, offs, vbuf)
                        do kk = 1, nb
                            write (unit=handle) b1a(kk), e1a(kk)
                            p0 = offs(kk) + 1; p1 = offs(kk + 1)
                            if (p1 >= p0) write (unit=handle) vbuf(p0:p1)
                        end do
                        deallocate(b1a, e1a, offs, vbuf)
                    else
                        allocate(b1a(nb), b2a(nb), e1a(nb), e2a(nb), offs(nb + 1), &
                                 vbuf(nb * h_bin(i, 1) * h_bin(i, 2)))
                        call fast_hist_extract_2d_c(int(i - 1, c_int), b1a, b2a, e1a, e2a, offs, vbuf)
                        do kk = 1, nb
                            write (unit=handle_pm) (/b1a(kk), b2a(kk)/), (/e1a(kk), e2a(kk)/)
                            p0 = offs(kk) + 1; p1 = offs(kk + 1)
                            if (p1 >= p0) write (unit=handle_pm) vbuf(p0:p1)
                        end do
                        deallocate(b1a, b2a, e1a, e2a, offs, vbuf)
                    end if
                else
                    bg = h_start(i)
                    ed = h_blocks(i) + h_start(i) - 1
                    if (ap_hist_dim(i) < 2) then
                        histogram(1:h_bin(i, 1), bg:ed) = h_n_stored(i) * histogram(1:h_bin(i, 1), bg:ed)
                        if (ap_hist_dim(i) == 0) then
                            if (h_bin(i, 1) /= 1) error stop " 0d histogram must have 1 bin only."
                            write (unit=handle_pops) histogram(1, bg:ed)
                        else
                            call histogram_write_compat_sparse(handle, i, histogram(1:h_bin(i, 1), bg:ed))
                        end if
                    else
                        histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed) = &
                            h_n_stored(i) * histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed)
                        call histogram2d_write_compat_sparse(handle_pm, i, histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed))
                    end if
                end if
            end do
        end block"""
    txt = txt.replace(old_hw, new_hw, 1)

    # 6. Wire fast zero-copy ping-pong + fast_bin_dither loop inside high_level::run()
    old_run_head = "        use integrator, only: integrator_integrate, integrator_points"
    assert old_run_head in txt
    txt = txt.replace(
        old_run_head,
        "        use integrator, only: integrator_integrate, integrator_integrate_fast, integrator_points, use_dprkn8\n"
        "        use fast_bin_iface, only: fast_bin_active, fast_bin_any_psf_conv, fast_bin_reset_c",
        1,
    )
    # Expose use_dprkn8 as public in module integrator
    txt = txt.replace(
        "    logical, private :: use_dprkn8 = .false.",
        "    logical, public :: use_dprkn8 = .false.",
        1,
    )

    old_run_loop = """        alldone = .false.
        print *, "  ** Starting Orbit Calculations"
        if (Omega /= 0.0_dp) print*,"Pattern speed ==================== ", Omega ! (BT)
        do  ! for each orbit

            call cpu_time(t1)

            call histogram_reset()
            call qgrid_reset()
            first = .true.
            do ! for all dithers
                call integrator_integrate(pos, vel, type, done, first, alldone)
                first = .false.
                if (done .or. alldone) exit

                call qgrid_store(pos(:, :), vel(:, :), type)
                first = .true.
                do ! for all projections
                    call project(type, pos, vel, proj, losvel, vel2d, done, first)
                    if (done) exit
                    first = .false.

                    block
                        real(kind=dp) :: p_xmin, p_xmax, p_ymin, p_ymax, pad
                        logical :: any_hit, ap_hit(aperture_n)
                        p_xmin = minval(proj(:, 1)); p_xmax = maxval(proj(:, 1))
                        p_ymin = minval(proj(:, 2)); p_ymax = maxval(proj(:, 2))
                        do i = 1, psf_n
                            pad = psf_max_pad(i)
                            any_hit = .false.
                            do ap = 1, aperture_n
                                if (i == aperture_psf(ap)) then
                                    ap_hit(ap) = aperture_boxed_overlaps(ap, p_xmin, p_xmax, p_ymin, p_ymax, pad)
                                    if (ap_hit(ap)) any_hit = .true.
                                end if
                            end do
                            if (.not. any_hit) then
                                do ap = 1, aperture_n
                                    if (i == aperture_psf(ap)) call histogram_add_n_stored(ap, size(proj, 1))
                                end do
                                cycle
                            end if
                            if (psf_needs_conv(i)) then
                                call psf_gaussian(i, proj, vec_gauss)
                                do ap = 1, aperture_n
                                    if (i == aperture_psf(ap)) then
                                        if (ap_hit(ap)) then
                                            call histogram_boxed_store_fused(ap, vec_gauss, losvel, vel2d)
                                        else
                                            call histogram_add_n_stored(ap, size(proj, 1))
                                        end if
                                    end if
                                end do
                            else
                                do ap = 1, aperture_n
                                    if (i == aperture_psf(ap)) then
                                        if (ap_hit(ap)) then
                                            call histogram_boxed_store_fused(ap, proj, losvel, vel2d)
                                        else
                                            call histogram_add_n_stored(ap, size(proj, 1))
                                        end if
                                    end if
                                end do
                            end if
                        end do
                    end block
                end do
            end do
            if (alldone) exit
            call output_write()
            call cpu_time(t2)
            print *, "  * Time spent one orbit:", t2 - t1, " seconds"
        end do"""
    assert old_run_loop in txt
    new_run_loop = """        alldone = .false.
        fast_bin_active = (Omega == 0.0_dp .and. use_dprkn8)
        print *, "  ** Starting Orbit Calculations"
        if (fast_bin_active) print *, "  ** Fast AVX-512 bin_orbit + zero-copy ping-pong ACTIVE"
        if (Omega /= 0.0_dp) print*,"Pattern speed ==================== ", Omega ! (BT)

        block
            real(kind=dp), allocatable :: pos_buf(:, :, :), vel_buf(:, :, :)
            integer(kind=i4b) :: cur_slot, bak_slot, any_psf_flag
            logical :: have_backup
            if (fast_bin_active) then
                allocate(pos_buf(integrator_points, 3, 0:1), vel_buf(integrator_points, 3, 0:1))
                cur_slot = 0
                have_backup = .false.
            end if

            do  ! for each orbit
                call cpu_time(t1)
                if (fast_bin_active) then
                    call fast_bin_reset_c()
                    if (fast_bin_any_psf_conv) call histogram_reset()
                else
                    call histogram_reset()
                    call qgrid_reset()
                end if

                first = .true.
                do ! for all dithers
                    if (fast_bin_active) then
                        bak_slot = 1 - cur_slot
                        call integrator_integrate_fast(pos_buf(:, :, cur_slot), vel_buf(:, :, cur_slot), &
                            pos_buf(:, :, bak_slot), vel_buf(:, :, bak_slot), have_backup, &
                            type, any_psf_flag, done, first, alldone)
                        first = .false.
                        if (done .or. alldone) exit
                        if (any_psf_flag /= 0) then
                            ! Legacy PSF>0 hybrid fallback (ONLY for PSF-convolved apertures!)
                            block
                                logical :: pfirst, pdone, any_hit, ap_hit(aperture_n)
                                real(kind=dp) :: p_xmin, p_xmax, p_ymin, p_ymax, pad
                                pfirst = .true.
                                do
                                    call project(type, pos_buf(:, :, cur_slot), vel_buf(:, :, cur_slot), &
                                                 proj, losvel, vel2d, pdone, pfirst)
                                    if (pdone) exit
                                    pfirst = .false.
                                    p_xmin = minval(proj(:, 1)); p_xmax = maxval(proj(:, 1))
                                    p_ymin = minval(proj(:, 2)); p_ymax = maxval(proj(:, 2))
                                    do i = 1, psf_n
                                        if (.not. psf_needs_conv(i)) cycle
                                        pad = psf_max_pad(i)
                                        any_hit = .false.
                                        do ap = 1, aperture_n
                                            if (i == aperture_psf(ap)) then
                                                ap_hit(ap) = aperture_boxed_overlaps(ap, p_xmin, p_xmax, p_ymin, p_ymax, pad)
                                                if (ap_hit(ap)) any_hit = .true.
                                            end if
                                        end do
                                        if (.not. any_hit) then
                                            do ap = 1, aperture_n
                                                if (i == aperture_psf(ap)) call histogram_add_n_stored(ap, size(proj, 1))
                                            end do
                                            cycle
                                        end if
                                        call psf_gaussian(i, proj, vec_gauss)
                                        do ap = 1, aperture_n
                                            if (i == aperture_psf(ap)) then
                                                if (ap_hit(ap)) then
                                                    call histogram_boxed_store_fused(ap, vec_gauss, losvel, vel2d)
                                                else
                                                    call histogram_add_n_stored(ap, size(proj, 1))
                                                end if
                                            end if
                                        end do
                                    end do
                                end do
                            end block
                        end if
                        cur_slot = 1 - cur_slot
                    else
                        call integrator_integrate(pos, vel, type, done, first, alldone)
                        first = .false.
                        if (done .or. alldone) exit

                        call qgrid_store(pos(:, :), vel(:, :), type)
                        first = .true.
                        do ! for all projections
                            call project(type, pos, vel, proj, losvel, vel2d, done, first)
                            if (done) exit
                            first = .false.

                            block
                                real(kind=dp) :: p_xmin, p_xmax, p_ymin, p_ymax, pad
                                logical :: any_hit, ap_hit(aperture_n)
                                p_xmin = minval(proj(:, 1)); p_xmax = maxval(proj(:, 1))
                                p_ymin = minval(proj(:, 2)); p_ymax = maxval(proj(:, 2))
                                do i = 1, psf_n
                                    pad = psf_max_pad(i)
                                    any_hit = .false.
                                    do ap = 1, aperture_n
                                        if (i == aperture_psf(ap)) then
                                            ap_hit(ap) = aperture_boxed_overlaps(ap, p_xmin, p_xmax, p_ymin, p_ymax, pad)
                                            if (ap_hit(ap)) any_hit = .true.
                                        end if
                                    end do
                                    if (.not. any_hit) then
                                        do ap = 1, aperture_n
                                            if (i == aperture_psf(ap)) call histogram_add_n_stored(ap, size(proj, 1))
                                        end do
                                        cycle
                                    end if
                                    if (psf_needs_conv(i)) then
                                        call psf_gaussian(i, proj, vec_gauss)
                                        do ap = 1, aperture_n
                                            if (i == aperture_psf(ap)) then
                                                if (ap_hit(ap)) then
                                                    call histogram_boxed_store_fused(ap, vec_gauss, losvel, vel2d)
                                                else
                                                    call histogram_add_n_stored(ap, size(proj, 1))
                                                end if
                                            end if
                                        end do
                                    else
                                        do ap = 1, aperture_n
                                            if (i == aperture_psf(ap)) then
                                                if (ap_hit(ap)) then
                                                    call histogram_boxed_store_fused(ap, proj, losvel, vel2d)
                                                else
                                                    call histogram_add_n_stored(ap, size(proj, 1))
                                                end if
                                            end if
                                        end do
                                    end if
                                end do
                            end block
                        end do
                    end if
                end do
                if (alldone) exit
                call output_write()
                call cpu_time(t2)
                print *, "  * Time spent one orbit:", t2 - t1, " seconds"
            end do
            if (allocated(pos_buf)) deallocate(pos_buf, vel_buf)
        end block"""
    txt = txt.replace(old_run_loop, new_run_loop, 1)
    f.write_text(txt)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _make_orblib_in(is_box: bool, start_orb: int, n_orb: int, psf0: bool = True, drop_lvm: bool = False) -> str:
    src = M012 / ("infil/orblibbox.in" if is_box else "infil/orblib.in")
    lines = src.read_text().splitlines()
    if not drop_lvm:
        out = []
        for line in lines:
            if "[starting orbit]" in line:
                out.append(f"{start_orb}\t[starting orbit]")
            elif "[orbits to integrate" in line:
                out.append(f"{n_orb}\t[orbits to integrate]")
            elif psf0 and "[weight, sigma of comp 1 of kins psf" in line:
                out.append(f"1.0 0.0\t[{line.split('[', 1)[1]}")
            else:
                out.append(line)
        return "\n".join(out) + "\n"
    # Pack v2: drop LVM (aperture 3 / psf 3) -> 4 datasets: veldist(1D), hst_pm(2D), gaia_pm(2D), rvs(1D)
    bfile = "datfil/beginbox.dat" if is_box else "datfil/begin.dat"
    return "\n".join([
        "4242",
        "infil/parameters_pot.in",
        bfile,
        "200",
        "50000",
        str(start_orb),
        str(n_orb),
        "1.0d-5",
        "4",
        "1", "1", "1", "1",
        "1.0 0.0", "1.0 0.0", "1.0 0.0", "1.0 0.0",
        "4",
        '"infil/veldist_aperture.dat"', "1", "1",
        '"infil/hst_veldist_aperture.dat"', "2", "2",
        '"infil/gaia_veldist_aperture.dat"', "3", "2",
        '"infil/rvs_veldist_aperture.dat"', "4", "1",
        "168.3830257437981 0.0 23",
        "165.61277588006868 0.0 23",
        "165.61277588006868 0.0 23",
        "111.44684050137458 0.0 27",
        "111.44684050137458 0.0 27",
        "125.9681442762431 0.0 27",
        "1", "1", "1", "1",
        '"infil/veldist_bins.dat"',
        '"infil/hst_veldist_bins.dat"',
        '"infil/gaia_veldist_bins.dat"',
        '"infil/rvs_veldist_bins.dat"',
        '"datfil/orblib_qgrid.dat"',
        '"datfil/orblib_losvd_hist.dat"',
        '"datfil/orblib_pm_hist.dat"',
        '"datfil/orblib.dat_orbclass.out"',
    ]) + "\n"


def _prep_run_dir(rdir: Path) -> None:
    if rdir.exists():
        shutil.rmtree(rdir)
    (rdir / "datfil").mkdir(parents=True)
    os.symlink(M012 / "infil", rdir / "infil")
    os.symlink(M012 / "interpolgrid_v3", rdir / "interpolgrid_v3")
    os.symlink(M012 / "datfil/begin.dat", rdir / "datfil/begin.dat")
    os.symlink(M012 / "datfil/beginbox.dat", rdir / "datfil/beginbox.dat")


def _run_orblib(exe: Path, rdir: Path, in_txt: str, integ: str) -> dict:
    _prep_run_dir(rdir)
    env = os.environ.copy()
    env["DYNAMITE_INTEGRATOR"] = integ
    env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
    t0 = time.perf_counter()
    p = subprocess.run([str(exe)], cwd=rdir, env=env, input=in_txt, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        print(p.stdout[-2000:], flush=True)
        raise RuntimeError(f"{exe} failed rc={p.returncode}")
    m = re.search(r"Time spent calculating\s*:\s*([0-9.Ee+-]+)", p.stdout)
    cpu = float(m.group(1)) if m else wall
    m2 = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)", p.stdout)
    nfcn = int(m2.group(2)) if m2 else 0
    return {"cpu_s": cpu, "wall_s": wall, "nfcn": nfcn}


def _diff_fortran_records(f1: Path, f2: Path) -> dict:
    """Compare two Fortran unformatted binary files record-by-record."""
    b1, b2 = f1.read_bytes(), f2.read_bytes()
    if b1 == b2:
        return {"exact": True, "size_1": len(b1), "size_2": len(b2), "max_abs_diff": 0.0, "n_diff_recs": 0}
    pos1 = pos2 = 0
    nrec = ndiff = 0
    max_d = 0.0
    while pos1 < len(b1) and pos2 < len(b2):
        l1 = struct.unpack_from("<i", b1, pos1)[0]
        l2 = struct.unpack_from("<i", b2, pos2)[0]
        p1 = b1[pos1 + 4 : pos1 + 4 + l1]
        p2 = b2[pos2 + 4 : pos2 + 4 + l2]
        pos1 += l1 + 8
        pos2 += l2 + 8
        nrec += 1
        if p1 != p2:
            ndiff += 1
            if l1 == l2 and l1 % 8 == 0:
                v1 = struct.unpack(f"<{l1//8}d", p1)
                v2 = struct.unpack(f"<{l2//8}d", p2)
                for a, b in zip(v1, v2):
                    max_d = max(max_d, abs(a - b))
    return {"exact": False, "size_1": len(b1), "size_2": len(b2), "n_recs": nrec, "n_diff_recs": ndiff, "max_abs_diff": max_d}


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if BUILD.exists():
        shutil.rmtree(BUILD)
    shutil.copytree(SRC_FORT, BUILD, ignore=_COPY_IGNORE)
    _patch_orblib(BUILD)
    shutil.copy2(ROOT / "fast_bin_orbit.cpp", BUILD / "fast_bin_orbit.cpp")

    print("=== Compiling Round 1B fast_bin_orbit.cpp + orblib_new_mirror ===", flush=True)
    subprocess.run(
        "g++ -std=c++20 -O3 -march=x86-64-v4 -fno-math-errno -Wall -Wextra -c fast_bin_orbit.cpp -o fast_bin_orbit.o",
        cwd=BUILD, shell=True, check=True,
    )
    fflags = "-ffast-math -O3 -march=native -fomit-frame-pointer -m64 -funroll-loops -ffree-line-length-none -std=legacy"
    fsrcs = (
        "ran1_nr.f sub/numeric_kinds_f.f90 sub/dqxgs.f sub/ellipint.f90 "
        "iniparam_f.f90 triaxpotent.f90 dmpotent.f90 interpolpotent.f90 "
        "sub/specfunc_beta.f90 sub/numrec_arloc.f sub/dop853.f "
        "dprkn_integrators.f90 orblib_f_new_mirror.f90 orblibprogram.f90"
    )
    subprocess.run(
        f"gfortran {fflags} {fsrcs} fast_bin_orbit.o -lstdc++ -lm -o orblib_new_mirror_fastbin",
        cwd=BUILD, shell=True, check=True,
    )
    fast_exe = BUILD / "orblib_new_mirror_fastbin"

    # =========================================================================
    # PART 1: Byte-for-Byte SHA-256 Verification (PSF=0 all 6 shells + PSF=1.0 hybrid!)
    # =========================================================================
    print("\n=== PART 1: SHA-256 Byte-Identity Verification ===", flush=True)
    sha_checks = []
    check_cases = [
        ("tub_E05_psf0", False, 5, 3, True),
        ("tub_E15_psf0", False, 15, 3, True),
        ("tub_E25_psf0", False, 25, 3, True),
        ("box_E05_psf0", True, 5, 3, True),
        ("box_E15_psf0", True, 15, 3, True),
        ("box_E25_psf0", True, 25, 3, True),
        ("tub_E15_psf1_hybrid", False, 15, 2, False),
    ]
    for tag, is_box, e, nb, psf0 in check_cases:
        start_b = (e - 1) * 500 + (13 - 1) * 20 + 1
        in_txt = _make_orblib_in(is_box, start_b, nb, psf0=psf0, drop_lvm=False)
        d_base = WORK / f"chk_base_{tag}"
        d_fast = WORK / f"chk_fast_{tag}"
        rb = _run_orblib(BASE_EXE, d_base, in_txt, "dprkn8")
        rf = _run_orblib(fast_exe, d_fast, in_txt, "dprkn8")
        pfx = "orblibbox" if is_box else "orblib"
        out_files = [f"{pfx}_qgrid.dat", f"{pfx}_losvd_hist.dat", f"{pfx}_pm_hist.dat", f"{pfx}.dat_orbclass.out"]
        fchk = {}
        all_sha = True
        for fn in out_files:
            p1, p2 = d_base / "datfil" / fn, d_fast / "datfil" / fn
            h1, h2 = _sha256(p1), _sha256(p2)
            eq = (h1 == h2)
            if not eq:
                all_sha = False
                if fn.endswith(".dat"):
                    fchk[fn] = _diff_fortran_records(p1, p2)
                else:
                    fchk[fn] = {"exact": False, "sha1": h1[:12], "sha2": h2[:12]}
            else:
                fchk[fn] = {"exact": True, "sha": h1[:12]}
        sha_checks.append({"tag": tag, "all_sha256_match": all_sha, "files": fchk, "base_cpu": rb["cpu_s"], "fast_cpu": rf["cpu_s"]})
        print(f"  [{tag:20s}] SHA256_ALL={all_sha}  base={rb['cpu_s']:.2f}s -> fast={rf['cpu_s']:.2f}s ({rb['cpu_s']/rf['cpu_s']:.2f}x)  {fchk}", flush=True)
        shutil.rmtree(d_base, ignore_errors=True)
        shutil.rmtree(d_fast, ignore_errors=True)

    # =========================================================================
    # PART 2: ABAB-Interleaved Speedup Benchmark (10 bundles = 270 dithers each)
    # =========================================================================
    print("\n=== PART 2: ABAB-Interleaved Speedup Benchmark (10 bundles = 270 dithers) ===", flush=True)
    bench_runs = []
    shells = [
        ("tub_E05", False, 5), ("tub_E15", False, 15), ("tub_E25", False, 25),
        ("box_E05", True, 5),  ("box_E15", True, 15),  ("box_E25", True, 25),
    ]
    for tag, is_box, e in shells:
        start_b = (e - 1) * 500 + (13 - 1) * 20 + 1
        in_5ds = _make_orblib_in(is_box, start_b, 10, psf0=True, drop_lvm=False)
        in_4ds = _make_orblib_in(is_box, start_b, 10, psf0=True, drop_lvm=True)
        for rep in range(2):
            variants = [
                ("dop853_base_5ds", BASE_EXE, in_5ds, "dop853"),
                ("dprkn8_base_5ds", BASE_EXE, in_5ds, "dprkn8"),
                ("dprkn8_fastbin_5ds", fast_exe, in_5ds, "dprkn8"),
                ("dprkn8_fastbin_4ds", fast_exe, in_4ds, "dprkn8"),
            ]
            for vname, exe, itxt, integ in variants:
                rdir = WORK / f"b_{tag}_{vname}_r{rep}"
                r = _run_orblib(exe, rdir, itxt, integ)
                r.update({"shell": tag, "variant": vname, "rep": rep})
                bench_runs.append(r)
                print(f"  [{tag} {vname:19s} r{rep}] cpu={r['cpu_s']:6.2f}s wall={r['wall_s']:6.2f}s nfcn={r['nfcn']}", flush=True)
                shutil.rmtree(rdir, ignore_errors=True)

    out = {"sha_checks": sha_checks, "bench_runs": bench_runs}
    out_path = RES / "r1b_bin_orbit.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
