#!/usr/bin/env python3
"""Round 3 Grand Finale: Fused C++20 AVX-512 SIMT8 DPRKN8 (Layout D+pf) + Upgraded AVX-512 bin_orbit
integrated end-to-end inside orblib_new_mirror + OpenMP ip_setup_grid + Intel icpx shootout.

Outputs:
  $W/perf_scan/results/r3_fused_e2e.json
"""

from __future__ import annotations

import hashlib
import json
import math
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
BUILD = ROOT / "build_r3"
WORK = ROOT / "work_r3"
RES = ROOT / "results"

_COPY_IGNORE = shutil.ignore_patterns(
    "cuter", "galahad-2.3", "hsl", "orbgen_partgen",
    "*.o", "*.mod", "orblib_new_mirror", "orblib_bar",
    "orbitstart", "orbitstart_bar", "triaxmass", "triaxmassbin", "sbh_probe",
)


FAST_ENGINE_IFACE = """
module fast_engine_iface
    use iso_c_binding
    implicit none
    public
    logical, save :: fast_fused_active = .false.
    integer(c_int), save :: fast_dense_mode = 1_c_int  ! 0=Dense76, 1=FREE76

    interface
        subroutine fast_engine_pot_init_c(cx, cy, cz, inv_lnrstep, lnrminp, inv_etastep, inv_xistep, &
                rmin2, rmax2, rc3, core_ax, core_ay, core_az, use_hcore, &
                gm_bh, soft2, dm_type, nfw_pref, inv_rc, tp_cb, en_cb) bind(C, name="fast_engine_pot_init_c")
            import :: c_double, c_int, c_ptr, c_funptr
            type(c_ptr), value :: cx, cy, cz
            real(c_double), value :: inv_lnrstep, lnrminp, inv_etastep, inv_xistep
            real(c_double), value :: rmin2, rmax2, rc3, core_ax, core_ay, core_az
            integer(c_int), value :: use_hcore, dm_type
            real(c_double), value :: gm_bh, soft2, nfw_pref, inv_rc
            type(c_funptr), value :: tp_cb, en_cb
        end subroutine fast_engine_pot_init_c

        subroutine fast_qgrid_init_c(n1, n2, n3, light_only, lr2_in, ltan2th_in, ltanph_in) &
                bind(C, name="fast_qgrid_init_c")
            import :: c_int, c_double
            integer(c_int), value :: n1, n2, n3, light_only
            real(c_double), intent(in) :: lr2_in(*), ltan2th_in(*), ltanph_in(*)
        end subroutine fast_qgrid_init_c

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

        subroutine fast_fused_bundle_c(n_dith, y0_in, xend_in, step_out_in, xout_init_in, &
                rtol, atol, nmax, n_orbits, n_pts, dense_mode, otypes_out, moments_out, &
                tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct, tot_calls) bind(C, name="fast_fused_bundle_c")
            import :: c_int, c_int64_t, c_double
            integer(c_int), value :: n_dith, nmax, n_pts, dense_mode
            real(c_double), value :: rtol, atol, n_orbits
            real(c_double), intent(in) :: y0_in(*), xend_in(*), step_out_in(*), xout_init_in(*)
            integer(c_int), intent(out) :: otypes_out(*)
            real(c_double), intent(out) :: moments_out(*)
            integer(c_int64_t), intent(inout) :: tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct, tot_calls
        end subroutine fast_fused_bundle_c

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

contains
    subroutine tp_accel_tramp_c(x, y, z, vx, vy, vz) bind(C, name="tp_accel_tramp_c")
        use triaxpotent, only: tp_accel
        real(c_double), intent(in)  :: x, y, z
        real(c_double), intent(out) :: vx, vy, vz
        call tp_accel(x, y, z, vx, vy, vz)
    end subroutine tp_accel_tramp_c

    subroutine energy_tramp_c(y, e) bind(C, name="energy_tramp_c")
        use interpolpot, only: ip_potent
        real(c_double), intent(in)  :: y(6)
        real(c_double), intent(out) :: e
        real(c_double) :: ep
        call ip_potent(y(1), y(2), y(3), ep)
        e = ep - 0.5_c_double * (y(4)*y(4) + y(5)*y(5) + y(6)*y(6))
    end subroutine energy_tramp_c
end module fast_engine_iface
"""


def _patch_r3_sources(bdir: Path) -> None:
    """Patch interpolpotent.f90, dmpotent.f90, triaxpotent.f90, and orblib_f_new_mirror.f90."""
    # 1. triaxpotent.f90: threadprivate for OpenMP ip_setup_grid
    tp = bdir / "triaxpotent.f90"
    tt = tp.read_text()
    old_tp = "    integer(kind=i4b), private:: gn  ! global gauss index number"
    assert old_tp in tt
    tt = tt.replace(old_tp, old_tp + "\n    !$OMP THREADPRIVATE(gx, gy, gz, gn)", 1)
    tp.write_text(tt)

    # 2. interpolpotent.f90: export C pointers + OpenMP ip_setup_grid
    ip = bdir / "interpolpotent.f90"
    it = ip.read_text()
    assert "public :: ip_potent, ip_accel, ip_setup, ip_setup_bar, ip_stop" in it
    it = it.replace(
        "public :: ip_potent, ip_accel, ip_setup, ip_setup_bar, ip_stop",
        "public :: ip_potent, ip_accel, ip_setup, ip_setup_bar, ip_stop, ip_export_c",
        1,
    )
    assert "real(kind=dp), private, allocatable :: cx(:, :, :), cy(:, :, :), cz(:, :, :)" in it
    it = it.replace(
        "real(kind=dp), private, allocatable :: cx(:, :, :), cy(:, :, :), cz(:, :, :)",
        "real(kind=dp), private, allocatable, target :: cx(:, :, :), cy(:, :, :), cz(:, :, :)",
        1,
    )
    old_grid_lp = """        cx = 0.0_dp; cy = 0.0_dp; cz = 0.0_dp

        do k = 1, nPhi
            xi = dble(k - 1) * xistep
            if (k == 1)    xi = tinyval
            if (k == nPhi) xi = 1.0_dp - tinyval
            c_ph = (1.0_dp - xi) / sqrt(xi*xi + (1.0_dp - xi)**2)
            s_ph = xi / sqrt(xi*xi + (1.0_dp - xi)**2)
            do j = 1, nTheta"""
    assert old_grid_lp in it
    new_grid_lp = """        cx = 0.0_dp; cy = 0.0_dp; cz = 0.0_dp

        !$OMP PARALLEL DO COLLAPSE(2) SCHEDULE(DYNAMIC) &
        !$OMP PRIVATE(k, j, i, xi, c_ph, s_ph, eta, c_th, s_th, r, r3, sc, rho, x, y, z, vx, vy, vz)
        do k = 1, nPhi
            do j = 1, nTheta
                xi = dble(k - 1) * xistep
                if (k == 1)    xi = tinyval
                if (k == nPhi) xi = 1.0_dp - tinyval
                c_ph = (1.0_dp - xi) / sqrt(xi*xi + (1.0_dp - xi)**2)
                s_ph = xi / sqrt(xi*xi + (1.0_dp - xi)**2)"""
    it = it.replace(old_grid_lp, new_grid_lp, 1)
    ip_exp = """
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
    it = it.replace("end module interpolpot", ip_exp, 1)
    ip.write_text(it)

    # 3. dmpotent.f90: export NFW + sbh_present flag
    dm = bdir / "dmpotent.f90"
    dt = dm.read_text()
    assert "public:: dm_setup" in dt
    dt = dt.replace("public:: dm_setup", "public:: dm_setup, dm_export_c", 1)
    dm_exp = """
    subroutine dm_export_c(o_rhoc, o_rc, o_has_sbh)
        use iso_c_binding, only: c_double, c_int
        real(c_double), intent(out) :: o_rhoc, o_rc
        integer(c_int), intent(out) :: o_has_sbh
        o_rhoc = rhoc; o_rc = rc
        o_has_sbh = merge(1_c_int, 0_c_int, sbh_present)
    end subroutine dm_export_c
end module dmpotent
"""
    dt = dt.replace("end module dmpotent", dm_exp, 1)
    dm.write_text(dt)

    # 4. orblib_f_new_mirror.f90: wire fused SIMT8 + AVX-512 bin_orbit engine
    f = bdir / "orblib_f_new_mirror.f90"
    txt = f.read_text()
    assert "module integrator" in txt
    txt = txt.replace("module integrator", FAST_ENGINE_IFACE + "\nmodule integrator", 1)

    assert "    public  :: integrator_integrate" in txt
    txt = txt.replace(
        "    public  :: integrator_integrate",
        "    public  :: integrator_integrate, integrator_integrate_bundle_fused, integrator_can_fuse",
        1,
    )
    assert "    logical, private :: use_dprkn8 = .false." in txt
    txt = txt.replace(
        "    logical, private :: use_dprkn8 = .false.",
        "    logical, public :: use_dprkn8 = .false.\n    logical, public :: use_fast_engine = .false.",
        1,
    )
    assert "    integer(kind=i4b), public, allocatable, dimension(:, :) ::  bin_order" in txt
    txt = txt.replace(
        "    integer(kind=i4b), public, allocatable, dimension(:, :) ::  bin_order",
        "    integer(kind=i4b), public, allocatable, target, dimension(:, :) ::  bin_order",
        1,
    )
    # Fix duplicate dealloc of vel_old, pos_old
    old_de = "                        vcirc, tcirc, rcirc, regurizable, vel_old, pos_old)"
    assert old_de in txt
    txt = txt.replace(old_de, "                        vcirc, tcirc, rcirc, regurizable)", 1)

    # Extend integrator_select_method to check DYNAMITE_FAST_ENGINE and DYNAMITE_DENSE_MODE
    old_sel_end = '        if (use_dprkn8) then\n            print *, "  * Integrator method: DPRKN8 (8th-order FSAL RKN, Dense76, Omega=0)"'
    assert old_sel_end in txt
    new_sel_end = """        block
            use fast_engine_iface, only: fast_dense_mode
            use iso_c_binding, only: c_int
            character(len=32) :: ev2
            integer(kind=i4b) :: st2
            use_fast_engine = .false.
            fast_dense_mode = 1_c_int
            if (use_dprkn8) then
                ev2 = ""
                call get_environment_variable("DYNAMITE_FAST_ENGINE", ev2, status=st2)
                if (st2 == 0) then
                    select case (trim(adjustl(ev2)))
                    case ("1", "true", "TRUE", "yes", "YES")
                        use_fast_engine = .true.
                    end select
                end if
                ev2 = ""
                call get_environment_variable("DYNAMITE_DENSE_MODE", ev2, status=st2)
                if (st2 == 0) then
                    select case (trim(adjustl(ev2)))
                    case ("dense76", "DENSE76", "0")
                        fast_dense_mode = 0_c_int
                    case ("free76", "FREE76", "1")
                        fast_dense_mode = 1_c_int
                    end select
                end if
            end if
        end block
        if (use_dprkn8) then
            print *, "  * Integrator method: DPRKN8 (8th-order FSAL RKN, Dense76, Omega=0)" """
    txt = txt.replace(old_sel_end, new_sel_end, 1)

    # Add integrator_can_fuse + integrator_integrate_bundle_fused right after end subroutine integrator_integrate
    fused_subs = """
    logical function integrator_can_fuse()
        use initial_parameters, only: Omega, dm_profile_type, grav_const_km, xmbh, softl_km
        use interpolpot, only: ip_export_c
        use dmpotent, only: dm_export_c
        use fast_engine_iface, only: fast_engine_pot_init_c, tp_accel_tramp_c, energy_tramp_c
        use iso_c_binding, only: c_ptr, c_double, c_int, c_funloc
        type(c_ptr) :: pcx, pcy, pcz
        real(c_double) :: inv_lnr, lnrmin, inv_eta, inv_xi, rmin2, rmax2, rc3, cax, cay, caz
        real(c_double) :: rhoc_v, rc_v, nfw_pref, inv_rc
        integer(c_int) :: use_hcore, has_sbh

        integrator_can_fuse = .false.
        if (.not. use_fast_engine) return
        if (Omega /= 0.0_dp) return
        call dm_export_c(rhoc_v, rc_v, has_sbh)
        if (has_sbh /= 0 .or. dm_profile_type > 1) return
        if (dm_profile_type == 1 .and. rc_v > 0.0_dp) then
            nfw_pref = -4.0_dp * pi_d * grav_const_km * rhoc_v * (rc_v**3)
            inv_rc = 1.0_dp / rc_v
        else
            nfw_pref = 0.0_dp; inv_rc = 0.0_dp
        end if
        call ip_export_c(pcx, pcy, pcz, inv_lnr, lnrmin, inv_eta, inv_xi, &
                         rmin2, rmax2, rc3, cax, cay, caz, use_hcore)
        call fast_engine_pot_init_c(pcx, pcy, pcz, inv_lnr, lnrmin, inv_eta, inv_xi, &
                                    rmin2, rmax2, rc3, cax, cay, caz, use_hcore, &
                                    grav_const_km * xmbh, softl_km * softl_km, &
                                    int(dm_profile_type, c_int), nfw_pref, inv_rc, &
                                    c_funloc(tp_accel_tramp_c), c_funloc(energy_tramp_c))
        integrator_can_fuse = .true.
    end function integrator_can_fuse

    subroutine integrator_integrate_bundle_fused(alldone)
        use fast_engine_iface, only: fast_fused_bundle_c, fast_dense_mode
        use iso_c_binding, only: c_int, c_double
        logical, intent(out) :: alldone
        integer(kind=i4b) :: nd3, d, temporbit, seed_scratch, seed_warm, nmax_v
        real(kind=dp) :: ran1, seed_discard
        real(c_double), allocatable :: y0_b(:), xend_b(:), step_b(:), xout_b(:), mom_b(:)
        integer(c_int), allocatable :: otyp_b(:)

        integrator_current = integrator_current + 1
        if (integrator_current > integrator_start + integrator_number - 1) then
            alldone = .true.
            return
        end if
        alldone = .false.
        totalnotregularizable = 0
        seed_scratch = -1 - mod(integrator_seed + 7919*integrator_current, 2147483646)
        seed_discard = ran1(seed_scratch)
        do seed_warm = 1, 16
            seed_discard = ran1(1)
        end do
        print *, "  * Starting integrating :", integrator_current

        nd3 = integrator_dithering**3
        allocate(y0_b(6*nd3), xend_b(nd3), step_b(nd3), xout_b(nd3), otyp_b(nd3), mom_b(5*nd3))
        do d = 1, nd3
            call integrator_whichorbit(integrator_current, d, temporbit)
            if (regurizable(temporbit) == 1) totalnotregularizable = 1
            y0_b(6*(d-1)+1) = xini(temporbit)
            y0_b(6*(d-1)+2) = yini(temporbit)
            y0_b(6*(d-1)+3) = zini(temporbit)
            y0_b(6*(d-1)+4) = vxini(temporbit)
            y0_b(6*(d-1)+5) = vyini(temporbit)
            y0_b(6*(d-1)+6) = vzini(temporbit)
            xend_b(d) = integrator_n_orbits * tcirc(temporbit)
            step_b(d) = xend_b(d) / real(integrator_points + 4, dp)
            xout_b(d) = step_b(d) * (1.0_dp + ran1(1))
        end do
        nmax_v = max(floor(min(dble(huge(1_i4b) - 1), 1.0_dp/integrator_accuracy*integrator_n_orbits/200), kind=i4b), 100000_i4b)
        call fast_fused_bundle_c(int(nd3, c_int), y0_b, xend_b, step_b, xout_b, &
                                 integrator_accuracy, integrator_accuracy, int(nmax_v, c_int), &
                                 integrator_n_orbits, int(integrator_points, c_int), fast_dense_mode, &
                                 otyp_b, mom_b, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct, tot_calls)
        do d = 1, nd3
            integrator_orbittypes(d) = otyp_b(d)
            integrator_moments(1:5, d) = mom_b(5*(d-1)+1 : 5*d)
        end do
        deallocate(y0_b, xend_b, step_b, xout_b, otyp_b, mom_b)
    end subroutine integrator_integrate_bundle_fused
"""
    assert "    end subroutine integrator_integrate" in txt
    txt = txt.replace(
        "    end subroutine integrator_integrate",
        "    end subroutine integrator_integrate\n" + fused_subs,
        1,
    )

    # Wire qgrid_init + qgrid_write
    old_qg_end = "        call qgrid_reset()\n\n    end subroutine qgrid_setup"
    assert old_qg_end in txt
    txt = txt.replace(old_qg_end, """        call qgrid_reset()
        block
            use fast_engine_iface, only: fast_qgrid_init_c
            use iso_c_binding, only: c_int
            call fast_qgrid_init_c(int(quad_nr, c_int), int(quad_nth, c_int), int(quad_nph, c_int), &
                                   merge(1_c_int, 0_c_int, qgrid_light_only), &
                                   quad_lr2(2:quad_nr), quad_ltan2th(2:quad_nth), quad_ltanph(2:quad_nph))
        end block

    end subroutine qgrid_setup""", 1)

    old_qg_w = '        print *, "  * Writing intrisic moment octant"'
    assert old_qg_w in txt
    txt = txt.replace(old_qg_w, """        print *, "  * Writing intrisic moment octant"
        block
            use fast_engine_iface, only: fast_fused_active, fast_qgrid_extract_c
            if (fast_fused_active) then
                call fast_qgrid_extract_c(quadrant_light)
                write (unit=hdl) quadrant_light(:, :, :, :)
                return
            end if
        end block""", 1)

    # Wire histogram_setup + histogram_write
    old_hs = '        print *, "  ** Histogram module setup finished"'
    assert old_hs in txt
    txt = txt.replace(old_hs, """        block
            use fast_engine_iface, only: fast_bin_init_c, fast_bin_add_aperture_c
            use projection, only: theta_proj, phi_proj, psi_proj
            use aperture_boxed, only: aperture_boxed_params
            use psf, only: psf_needs_conv
            use binning, only: bin_order
            use iso_c_binding, only: c_int, c_ptr, c_loc, c_null_ptr
            integer(kind=i4b) :: k_ap, bx_v, by_v, psfc_v, b2_v
            real(kind=dp) :: r1_v, r2_v, sx_v, sy_v, b1_v, b2_d, idx_v, idy_v, bg2_v, ed2_v, wd2_v
            type(c_ptr) :: bo_ptr
            call fast_bin_init_c(int(aperture_n, c_int), theta_proj, phi_proj, psi_proj)
            do k_ap = 1, aperture_n
                call aperture_boxed_params(k_ap, r1_v, r2_v, sx_v, sy_v, b1_v, b2_d, idx_v, idy_v, bx_v)
                by_v = aperture_size(k_ap) / bx_v
                psfc_v = merge(1, 0, psf_needs_conv(aperture_psf(k_ap)))
                if (bin_type(k_ap) == 1) then
                    bo_ptr = c_loc(bin_order(1, k_ap))
                else
                    bo_ptr = c_null_ptr
                end if
                if (ap_hist_dim(k_ap) == 2) then
                    bg2_v = h_beg(k_ap, 2); ed2_v = h_end(k_ap, 2); wd2_v = h_width(k_ap, 2); b2_v = h_bin(k_ap, 2)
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
        print *, "  ** Histogram module setup finished\"""", 1)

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
    txt = txt.replace(old_hw, """        block
            use fast_engine_iface, only: fast_fused_active, fast_hist_extract_0d_c, &
                                         fast_hist_extract_1d_c, fast_hist_extract_2d_c
            use iso_c_binding, only: c_int
            integer(kind=i4b) :: nb, kk, p0, p1
            integer(c_int), allocatable :: b1a(:), b2a(:), e1a(:), e2a(:), offs(:)
            real(kind=dp), allocatable :: vbuf(:)
            do i = 1, h_n
                if (fast_fused_active) then
                    nb = h_blocks(i)
                    if (ap_hist_dim(i) == 0) then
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
                        allocate(b1a(nb), b2a(nb), e1a(nb), e2a(nb), offs(nb + 1), vbuf(nb * h_bin(i, 1) * h_bin(i, 2)))
                        call fast_hist_extract_2d_c(int(i - 1, c_int), b1a, b2a, e1a, e2a, offs, vbuf)
                        do kk = 1, nb
                            write (unit=handle_pm) (/b1a(kk), b2a(kk)/), (/e1a(kk), e2a(kk)/)
                            p0 = offs(kk) + 1; p1 = offs(kk + 1)
                            if (p1 >= p0) write (unit=handle_pm) vbuf(p0:p1)
                        end do
                        deallocate(b1a, b2a, e1a, e2a, offs, vbuf)
                    end if
                else
                    bg = h_start(i); ed = h_blocks(i) + h_start(i) - 1
                    if (ap_hist_dim(i) < 2) then
                        histogram(1:h_bin(i, 1), bg:ed) = h_n_stored(i) * histogram(1:h_bin(i, 1), bg:ed)
                        if (ap_hist_dim(i) == 0) then
                            write (unit=handle_pops) histogram(1, bg:ed)
                        else
                            call histogram_write_compat_sparse(handle, i, histogram(1:h_bin(i, 1), bg:ed))
                        end if
                    else
                        histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed) = h_n_stored(i) * histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed)
                        call histogram2d_write_compat_sparse(handle_pm, i, histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed))
                    end if
                end if
            end do
        end block""", 1)

    # Wire high_level::run() fast fused path (when all PSFs have psf_needs_conv == false and integrator_can_fuse())
    old_run_u = "        use integrator, only: integrator_integrate, integrator_points"
    assert old_run_u in txt
    txt = txt.replace(
        old_run_u,
        "        use integrator, only: integrator_integrate, integrator_integrate_bundle_fused, integrator_can_fuse, integrator_points\n"
        "        use fast_engine_iface, only: fast_fused_active, fast_bin_reset_c, fast_dense_mode",
        1,
    )
    old_run_start = '        alldone = .false.\n        print *, "  ** Starting Orbit Calculations"'
    assert old_run_start in txt
    txt = txt.replace(old_run_start, """        alldone = .false.
        fast_fused_active = integrator_can_fuse()
        if (fast_fused_active) then
            do i = 1, psf_n
                if (psf_needs_conv(i)) fast_fused_active = .false.
            end do
        end if
        print *, "  ** Starting Orbit Calculations"
        if (fast_fused_active) then
            print *, "  ** FUSED C++20 AVX-512 SIMT8 DPRKN8 (Layout D+pf) + AVX-512 bin_orbit ACTIVE! dense_mode=", fast_dense_mode
            do
                call cpu_time(t1)
                call fast_bin_reset_c()
                call integrator_integrate_bundle_fused(alldone)
                if (alldone) exit
                call output_write()
                call cpu_time(t2)
                print *, "  * Time spent one orbit:", t2 - t1, " seconds"
            end do
            print *, "  ** Finished Orbit Calculations"
            return
        end if""", 1)
    f.write_text(txt)


def _make_orblib_in(is_box: bool, start_orb: int, n_orb: int, drop_lvm: bool = False) -> str:
    src = M012 / ("infil/orblibbox.in" if is_box else "infil/orblib.in")
    if not drop_lvm:
        out = []
        for line in src.read_text().splitlines():
            if "[starting orbit]" in line:
                out.append(f"{start_orb}\t[starting orbit]")
            elif "[orbits to integrate" in line:
                out.append(f"{n_orb}\t[orbits to integrate]")
            elif "[weight, sigma of comp 1 of kins psf" in line:
                out.append(f"1.0 0.0\t[{line.split('[', 1)[1]}")
            else:
                out.append(line)
        return "\n".join(out) + "\n"
    bfile = "datfil/beginbox.dat" if is_box else "datfil/begin.dat"
    pfx = "orblibbox" if is_box else "orblib"
    return "\n".join([
        "4242", "infil/parameters_pot.in", bfile, "200", "50000", str(start_orb), str(n_orb), "1.0d-5",
        "4", "1", "1", "1", "1", "1.0 0.0", "1.0 0.0", "1.0 0.0", "1.0 0.0",
        "4",
        '"infil/veldist_aperture.dat"', "1", "1",
        '"infil/hst_veldist_aperture.dat"', "2", "2",
        '"infil/gaia_veldist_aperture.dat"', "3", "2",
        '"infil/rvs_veldist_aperture.dat"', "4", "1",
        "168.3830257437981 0.0 23",
        "165.61277588006868 0.0 23", "165.61277588006868 0.0 23",
        "111.44684050137458 0.0 27", "111.44684050137458 0.0 27",
        "125.9681442762431 0.0 27",
        "1", "1", "1", "1",
        '"infil/veldist_bins.dat"', '"infil/hst_veldist_bins.dat"', '"infil/gaia_veldist_bins.dat"', '"infil/rvs_veldist_bins.dat"',
        f'"datfil/{pfx}_qgrid.dat"', f'"datfil/{pfx}_losvd_hist.dat"', f'"datfil/{pfx}_pm_hist.dat"', f'"datfil/{pfx}.dat_orbclass.out"',
    ]) + "\n"


def _prep_run_dir(rdir: Path, link_grid: bool = True) -> None:
    if rdir.exists():
        shutil.rmtree(rdir)
    (rdir / "datfil").mkdir(parents=True)
    os.symlink(M012 / "infil", rdir / "infil")
    if link_grid:
        os.symlink(M012 / "interpolgrid_v3", rdir / "interpolgrid_v3")
    os.symlink(M012 / "datfil/begin.dat", rdir / "datfil/begin.dat")
    os.symlink(M012 / "datfil/beginbox.dat", rdir / "datfil/beginbox.dat")


def _run_orblib(exe: Path, rdir: Path, in_txt: str, env_extra: dict) -> dict:
    _prep_run_dir(rdir)
    env = os.environ.copy()
    env.update(env_extra)
    t0 = time.perf_counter()
    p = subprocess.run([str(exe)], cwd=rdir, env=env, input=in_txt, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        print(p.stdout[-2000:], flush=True)
        raise RuntimeError(f"{exe} failed rc={p.returncode}")
    m = re.search(r"Time spent calculating\s*:\s*([0-9.Ee+-]+)", p.stdout)
    cpu = float(m.group(1)) if m else wall
    m2 = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", p.stdout)
    nfcn = int(m2.group(2)) if m2 else 0
    nstep = int(m2.group(3)) if m2 else 0
    nrej = int(m2.group(5)) if m2 else 0
    return {"cpu_s": cpu, "wall_s": wall, "nfcn": nfcn, "nstep": nstep, "nrej": nrej}


def _read_qgrid_orbits(p: Path) -> list[list[float]]:
    b = p.read_bytes()
    pos = 0
    recs = []
    while pos + 4 <= len(b):
        ln = struct.unpack_from("<i", b, pos)[0]
        recs.append(b[pos + 4 : pos + 4 + ln])
        pos += ln + 8
    # Header = 5 recs; each orbit = 3 recs (meta, otypes, quadrant_light); trailing " " rec
    orbs = []
    for k in range(5, len(recs) - 1, 3):
        ql = recs[k + 2]
        orbs.append(list(struct.unpack(f"<{len(ql)//8}d", ql)))
    return orbs


def _compare_qgrid(p1: Path, p2: Path) -> dict:
    o1, o2 = _read_qgrid_orbits(p1), _read_qgrid_orbits(p2)
    num = den = max_d = 0.0
    for v1, v2 in zip(o1, o2):
        for a, b in zip(v1, v2):
            d = abs(a - b)
            num += d * d
            den += a * a
            if d > max_d:
                max_d = d
    return {"rel_l2": math.sqrt(num / max(den, 1e-30)), "max_abs": max_d}


def _compare_pm_or_losvd_totals(p1: Path, p2: Path, is_2d: bool) -> dict:
    """Parse sparse records and compare total L2 difference across all bins."""
    def load_recs(p: Path):
        b = p.read_bytes()
        pos = 0
        recs = []
        while pos + 4 <= len(b):
            ln = struct.unpack_from("<i", b, pos)[0]
            recs.append(b[pos + 4 : pos + 4 + ln])
            pos += ln + 8
        return recs
    r1, r2 = load_recs(p1), load_recs(p2)
    i1 = 0 if is_2d else 1  # losvd has 1 header record
    i2 = i1
    num = den = max_d = 0.0
    while i1 < len(r1) - 1 and i2 < len(r2) - 1:
        if is_2d:
            b1a, b2a, e1a, e2a = struct.unpack("<4i", r1[i1]); i1 += 1
            b1b, b2b, e1b, e2b = struct.unpack("<4i", r2[i2]); i2 += 1
            da = {}
            if b1a <= e1a and b2a <= e2a:
                vals = struct.unpack(f"<{len(r1[i1])//8}d", r1[i1]); i1 += 1
                idx = 0
                for j in range(b2a, e2a + 1):
                    for ii in range(b1a, e1a + 1):
                        da[(ii, j)] = vals[idx]; idx += 1
            db = {}
            if b1b <= e1b and b2b <= e2b:
                vals = struct.unpack(f"<{len(r2[i2])//8}d", r2[i2]); i2 += 1
                idx = 0
                for j in range(b2b, e2b + 1):
                    for ii in range(b1b, e1b + 1):
                        db[(ii, j)] = vals[idx]; idx += 1
            for k in set(da) | set(db):
                va, vb = da.get(k, 0.0), db.get(k, 0.0)
                d = abs(va - vb); num += d*d; den += va*va; max_d = max(max_d, d)
        else:
            ba, ea = struct.unpack("<2i", r1[i1]); i1 += 1
            bb, eb = struct.unpack("<2i", r2[i2]); i2 += 1
            da = {}
            if ba <= ea:
                vals = struct.unpack(f"<{len(r1[i1])//8}d", r1[i1]); i1 += 1
                for idx, ii in enumerate(range(ba, ea + 1)):
                    da[ii] = vals[idx]
            db = {}
            if bb <= eb:
                vals = struct.unpack(f"<{len(r2[i2])//8}d", r2[i2]); i2 += 1
                for idx, ii in enumerate(range(bb, eb + 1)):
                    db[ii] = vals[idx]
            for k in set(da) | set(db):
                va, vb = da.get(k, 0.0), db.get(k, 0.0)
                d = abs(va - vb); num += d*d; den += va*va; max_d = max(max_d, d)
    return {"rel_l2": math.sqrt(num / max(den, 1e-30)), "max_abs": max_d}


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    if BUILD.exists():
        shutil.rmtree(BUILD)
    shutil.copytree(SRC_FORT, BUILD, ignore=_COPY_IGNORE)
    _patch_r3_sources(BUILD)
    shutil.copy2(ROOT / "fast_orblib_engine.cpp", BUILD / "fast_orblib_engine.cpp")

    fflags = "-fopenmp -ffast-math -O3 -march=native -fomit-frame-pointer -m64 -funroll-loops -ffree-line-length-none -std=legacy"
    fsrcs = (
        "ran1_nr.f sub/numeric_kinds_f.f90 sub/dqxgs.f sub/ellipint.f90 "
        "iniparam_f.f90 triaxpotent.f90 dmpotent.f90 interpolpotent.f90 "
        "sub/specfunc_beta.f90 sub/numrec_arloc.f sub/dop853.f "
        "dprkn_integrators.f90 orblib_f_new_mirror.f90 orblibprogram.f90"
    )

    print("=== 1. Building Round 3 Fused Engine (g++ 11.5 -march=x86-64-v4 + OpenMP) ===", flush=True)
    subprocess.run(
        "g++ -std=c++20 -O3 -march=x86-64-v4 -fno-math-errno -Wall -Wextra -c fast_orblib_engine.cpp -o fast_orblib_engine_gpp.o",
        cwd=BUILD, shell=True, check=True,
    )
    subprocess.run(
        f"gfortran {fflags} {fsrcs} fast_orblib_engine_gpp.o -lstdc++ -lm -o orblib_r3_gpp",
        cwd=BUILD, shell=True, check=True,
    )
    exe_gpp = BUILD / "orblib_r3_gpp"

    # Optional Intel icpx 2025.2 build
    exe_icpx = None
    icpx_info: dict = {}
    icpx = "/opt/intel/oneapi/2025.2/bin/icpx"
    if Path(icpx).exists():
        print("=== 1b. Building Intel icpx 2025.2 (-march=znver4 -qopt-zmm-usage=high) ===", flush=True)
        env_i = os.environ.copy()
        env_i["LD_LIBRARY_PATH"] = "/opt/intel/oneapi/2025.2/lib:" + env_i.get("LD_LIBRARY_PATH", "")
        pc = subprocess.run(
            f"{icpx} -std=c++20 -O3 -march=znver4 -qopt-zmm-usage=high -fno-math-errno -c fast_orblib_engine.cpp -o fast_orblib_engine_icpx.o",
            cwd=BUILD, env=env_i, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if pc.returncode != 0:
            print(f"  [icpx compile err]: {pc.stdout[-600:]}", flush=True)
            icpx_info["error"] = pc.stdout[-400:]
        else:
            pl = subprocess.run(
                f"gfortran {fflags} {fsrcs} fast_orblib_engine_icpx.o -lstdc++ -lm -o orblib_r3_icpx",
                cwd=BUILD, env=env_i, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            if pl.returncode != 0:
                print(f"  [icpx link err]: {pl.stdout[-600:]}", flush=True)
                icpx_info["error"] = pl.stdout[-400:]
            else:
                exe_icpx = BUILD / "orblib_r3_icpx"
                print("  [icpx 2025.2] BUILD SUCCEEDED!", flush=True)

    # =========================================================================
    # 2. OpenMP ip_setup_grid Exactness & Speedup (1 vs 8 vs 16 threads)
    # =========================================================================
    print("\n=== 2. OpenMP ip_setup_grid Exactness & Speedup (1 vs 8 vs 16 threads) ===", flush=True)
    drv = BUILD / "grid_bench.f90"
    drv.write_text("program gb\n  use initial_parameters, only: iniparam\n  use interpolpot, only: ip_setup\n  call iniparam(); call ip_setup()\nend program gb\n")
    gsrcs = "ran1_nr.f sub/numeric_kinds_f.f90 sub/dqxgs.f sub/ellipint.f90 iniparam_f.f90 triaxpotent.f90 dmpotent.f90 interpolpotent.f90 sub/specfunc_beta.f90 sub/numrec_arloc.f grid_bench.f90"
    subprocess.run(f"gfortran {fflags} {gsrcs} -o grid_bench", cwd=BUILD, shell=True, check=True)
    ref_gsha = hashlib.sha256((M012 / "interpolgrid_v3").read_bytes()).hexdigest()
    omp_runs = {}
    for nth in (1, 8, 16):
        rdir = WORK / f"omp_t{nth}"
        _prep_run_dir(rdir, link_grid=False)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(nth)
        t0 = time.perf_counter()
        p = subprocess.run([str(BUILD / "grid_bench")], cwd=rdir, env=env,
                           input="infil/parameters_pot.in\n", text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        wall = time.perf_counter() - t0
        if p.returncode != 0:
            print(p.stdout[-1200:], flush=True)
            raise RuntimeError(f"grid_bench t={nth} failed")
        sha = hashlib.sha256((rdir / "interpolgrid_v3").read_bytes()).hexdigest()
        omp_runs[f"t{nth}"] = {"threads": nth, "wall_s": wall, "sha": sha[:16], "matches_prod": sha == ref_gsha}
        print(f"  [OpenMP grid t={nth:2d}] wall={wall:6.2f}s  sha={sha[:16]}  matches_prod={sha == ref_gsha}", flush=True)
        shutil.rmtree(rdir, ignore_errors=True)
    for k in omp_runs:
        omp_runs[k]["matches_t1"] = (omp_runs[k]["sha"] == omp_runs["t1"]["sha"])

    # =========================================================================
    # 3. Full End-to-End ABAB Benchmark & Observable Parity on 012_002 (6 shells)
    # =========================================================================
    print("\n=== 3. Full End-to-End orblib_new_mirror ABAB Benchmark (10 bundles = 270 dithers) ===", flush=True)
    shells = [
        ("tub_E05", False, 5), ("tub_E15", False, 15), ("tub_E25", False, 25),
        ("box_E05", True, 5),  ("box_E15", True, 15),  ("box_E25", True, 25),
    ]
    bench = []
    parity = []

    for tag, is_box, e in shells:
        start_b = (e - 1) * 500 + (13 - 1) * 20 + 1
        in_5ds = _make_orblib_in(is_box, start_b, 10, drop_lvm=False)
        in_4ds = _make_orblib_in(is_box, start_b, 10, drop_lvm=True)
        pfx = "orblibbox" if is_box else "orblib"

        variants = [
            ("dop853_prod_5ds", BASE_EXE, in_5ds, {"DYNAMITE_INTEGRATOR": "dop853", "DYNAMITE_QGRID_LIGHT_ONLY": "1", "OMP_NUM_THREADS": "1"}),
            ("dprkn8_fort_5ds", BASE_EXE, in_5ds, {"DYNAMITE_INTEGRATOR": "dprkn8", "DYNAMITE_QGRID_LIGHT_ONLY": "1", "OMP_NUM_THREADS": "1"}),
            ("r3_fused_d76_5ds", exe_gpp, in_5ds, {"DYNAMITE_INTEGRATOR": "dprkn8", "DYNAMITE_FAST_ENGINE": "1", "DYNAMITE_DENSE_MODE": "dense76", "DYNAMITE_QGRID_LIGHT_ONLY": "1", "OMP_NUM_THREADS": "1"}),
            ("r3_fused_f76_5ds", exe_gpp, in_5ds, {"DYNAMITE_INTEGRATOR": "dprkn8", "DYNAMITE_FAST_ENGINE": "1", "DYNAMITE_DENSE_MODE": "free76",  "DYNAMITE_QGRID_LIGHT_ONLY": "1", "OMP_NUM_THREADS": "1"}),
            ("r3_fused_f76_4ds", exe_gpp, in_4ds, {"DYNAMITE_INTEGRATOR": "dprkn8", "DYNAMITE_FAST_ENGINE": "1", "DYNAMITE_DENSE_MODE": "free76",  "DYNAMITE_QGRID_LIGHT_ONLY": "1", "OMP_NUM_THREADS": "1"}),
        ]
        if exe_icpx is not None and e == 15:
            variants.append(
                ("r3_icpx_f76_5ds", exe_icpx, in_5ds, {"DYNAMITE_INTEGRATOR": "dprkn8", "DYNAMITE_FAST_ENGINE": "1", "DYNAMITE_DENSE_MODE": "free76", "DYNAMITE_QGRID_LIGHT_ONLY": "1", "OMP_NUM_THREADS": "1", "LD_LIBRARY_PATH": "/opt/intel/oneapi/2025.2/lib:" + os.environ.get("LD_LIBRARY_PATH", "")})
            )

        r0_dirs: dict[str, Path] = {}
        for rep in range(2):
            for vname, exe, itxt, env_e in variants:
                rdir = WORK / f"{tag}_{vname}_r{rep}"
                r = _run_orblib(exe, rdir, itxt, env_e)
                r.update({"shell": tag, "variant": vname, "rep": rep})
                bench.append(r)
                print(f"  [{tag} {vname:17s} r{rep}] cpu={r['cpu_s']:6.2f}s wall={r['wall_s']:6.2f}s nfcn={r['nfcn']}", flush=True)
                if rep == 0 and vname in ("dop853_prod_5ds", "dprkn8_fort_5ds", "r3_fused_d76_5ds", "r3_fused_f76_5ds"):
                    r0_dirs[vname] = rdir
                else:
                    shutil.rmtree(rdir, ignore_errors=True)

        # Observable accuracy verification across all 4 outputs on rep 0!
        d_dop = r0_dirs["dop853_prod_5ds"] / "datfil"
        d_frt = r0_dirs["dprkn8_fort_5ds"] / "datfil"
        d_d76 = r0_dirs["r3_fused_d76_5ds"] / "datfil"
        d_f76 = r0_dirs["r3_fused_f76_5ds"] / "datfil"
        par_row = {
            "shell": tag,
            "f76_vs_fort_qgrid": _compare_qgrid(d_frt / f"{pfx}_qgrid.dat", d_f76 / f"{pfx}_qgrid.dat"),
            "f76_vs_fort_losvd": _compare_pm_or_losvd_totals(d_frt / f"{pfx}_losvd_hist.dat", d_f76 / f"{pfx}_losvd_hist.dat", False),
            "f76_vs_fort_pm":    _compare_pm_or_losvd_totals(d_frt / f"{pfx}_pm_hist.dat", d_f76 / f"{pfx}_pm_hist.dat", True),
            "d76_vs_fort_pm":    _compare_pm_or_losvd_totals(d_frt / f"{pfx}_pm_hist.dat", d_d76 / f"{pfx}_pm_hist.dat", True),
            "fort_vs_dop_pm":    _compare_pm_or_losvd_totals(d_dop / f"{pfx}_pm_hist.dat", d_frt / f"{pfx}_pm_hist.dat", True),
            "f76_vs_dop_pm":     _compare_pm_or_losvd_totals(d_dop / f"{pfx}_pm_hist.dat", d_f76 / f"{pfx}_pm_hist.dat", True),
        }
        parity.append(par_row)
        print(
            f"  [PARITY {tag}] f76 vs fort: qgrid_L2={par_row['f76_vs_fort_qgrid']['rel_l2']:.2e} "
            f"losvd_L2={par_row['f76_vs_fort_losvd']['rel_l2']:.2e} pm_L2={par_row['f76_vs_fort_pm']['rel_l2']:.2e} "
            f"| fort_vs_dop pm_L2={par_row['fort_vs_dop_pm']['rel_l2']:.2e} f76_vs_dop pm_L2={par_row['f76_vs_dop_pm']['rel_l2']:.2e}",
            flush=True,
        )
        for pdir in r0_dirs.values():
            shutil.rmtree(pdir, ignore_errors=True)

    out = {"omp_grid": omp_runs, "icpx": icpx_info, "bench": bench, "parity": parity}
    out_path = RES / "r3_fused_e2e.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nR3_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
