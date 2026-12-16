#!/usr/bin/env python3
"""Build, verify, and benchmark v13_champion on astro-node-13."""
import hashlib, os, re, shutil, subprocess, time
from pathlib import Path
import numpy as np

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
ROOT = W / "dr4std/inv/fort_prof"
SRC_V10 = ROOT / "src_v10_post"
CDIR = ROOT / "case_m71k_s13"

def copy_src(src_from: Path, src_to: Path):
    if src_to.exists():
        shutil.rmtree(src_to)
    shutil.copytree(
        src_from, src_to,
        ignore=shutil.ignore_patterns("*.o", "*.mod", "orblib_new_mirror"),
    )

def patch_v13(sdir: Path, nrad=256, ntheta=48, nphi=48):
    # --- 1. Compact L2/L3-resident fast_ip (256 x 48 x 48 = 14.2 MB, zero atan2, zero exp, magic 313) ---
    ip_src = f"""module interpolpot
    use numeric_kinds
    implicit none
    private

    public :: ip_potent, ip_accel, ip_setup, ip_setup_bar, ip_stop

    integer(kind=i4b), private, parameter :: nRadius = {nrad}, nTheta = {ntheta}, nPhi = {nphi}
    real(kind=dp), private, allocatable, dimension(:, :, :, :) :: grid
    real(kind=dp), private :: etastep, xistep, rlogstep, rlogminp, rmin2, rmax2
    real(kind=dp), private :: inv_etastep, inv_xistep, inv_lnrstep, lnrminp, rc3
    real(kind=dp), private :: core_ax, core_ay, core_az
    integer(kind=8), private :: count_Rmin = 0, count_Rmax = 0

contains

    subroutine ip_setup()
        use dmpotent, only: dm_setup
        use triaxpotent, only: tp_setup
        integer(kind=i4b) :: error
        error = 1
        allocate (grid(3, nradius, ntheta, nphi))
        call tp_setup()
        call dm_setup()
        call ip_read(error)
        if (error == 0) then
            call ip_init_recip()
            call ip_testaccuracy(error)
        end if
        if (error /= 0) then
            call ip_setup_grid()
            call ip_init_recip()
            call ip_save()
            call ip_testaccuracy(error)
            if (error /= 0) stop "failed to setup interpolation grid"
        end if
        print *, "  * Potential interpolation setup (v13 champion)"
    end subroutine ip_setup

    subroutine ip_setup_bar()
        use dmpotent, only: dm_setup
        use triaxpotent, only: tp_setup_bar
        integer(kind=i4b) :: error
        error = 1
        allocate (grid(3, nradius, ntheta, nphi))
        call tp_setup_bar()
        call dm_setup()
        call ip_read(error)
        if (error == 0) then
            call ip_init_recip()
            call ip_testaccuracy(error)
        end if
        if (error /= 0) then
            call ip_setup_grid()
            call ip_init_recip()
            call ip_save()
            call ip_testaccuracy(error)
            if (error /= 0) stop "failed to setup interpolation grid"
        end if
        print *, "  * Potential interpolation setup (v13 champion bar)"
    end subroutine ip_setup_bar

    subroutine ip_stop()
        use dmpotent, only: dm_stop
        print *, "  * Number of times inside rmin:", count_Rmin
        print *, "  * Number of times outside rmax:", count_Rmax
        deallocate (grid)
        call dm_stop()
    end subroutine ip_stop

    subroutine ip_init_recip()
        use dmpotent, only: dm_accel_nobh
        real(kind=dp) :: r_probe, vx, vy, vz
        inv_etastep = 1.0_dp / etastep
        inv_xistep  = 1.0_dp / xistep
        inv_lnrstep = 1.0_dp / (rlogstep * log(10.0_dp))
        lnrminp     = rlogminp * log(10.0_dp)
        r_probe = 1.0e-3_dp * sqrt(rmin2)
        call dm_accel_nobh(r_probe, r_probe, r_probe, vx, vy, vz)
        core_ax = -vx / r_probe
        core_ay = -vy / r_probe
        core_az = -vz / r_probe
    end subroutine ip_init_recip

    subroutine ip_setup_grid()
        use initial_parameters, only: sigobs_km, rlogmax, conversion_factor, rlogmin
        use dmpotent, only: dm_accel_nobh
        use triaxpotent, only: sigintr_km
        integer(kind=i4b) :: i, j, k
        real(kind=dp) :: x, y, z, r, r3, eta, xi, rho, s_th, c_th, s_ph, c_ph, sc
        real(kind=dp) :: vx, vy, vz, rlogpolmax, tinyval
        real(kind=sp) :: time1, time2

        print *, " Setting up v13 interpolating grid:", nradius, ntheta, nphi
        call cpu_time(time1)

        rmin2 = (minval(sigobs_km)/10.0_dp)**2
        rmax2 = (max(maxval(sigintr_km)*10.0_dp, 10.0_dp**(rlogmax + 1.0_dp)*conversion_factor))**2
        rc3   = (minval(sigobs_km))**3

        rlogminp   = min(log10(minval(sigobs_km)/10.0_dp), rlogmin + log10(conversion_factor) - 2.0_dp)
        rlogpolmax = log10(sqrt(rmax2))
        rmin2      = (10.0_dp**rlogminp)**2

        rlogstep = (rlogpolmax - rlogminp) / (nRadius - 1.0_dp)
        etastep  = 1.0_dp / (nTheta - 1.0_dp)
        xistep   = 1.0_dp / (nPhi - 1.0_dp)
        tinyval  = 1.0e-7_dp

        do k = 1, nPhi
            xi = (k - 1) * xistep
            if (k == 1)    xi = tinyval
            if (k == nPhi) xi = 1.0_dp - tinyval
            c_ph = (1.0_dp - xi) / sqrt(xi*xi + (1.0_dp - xi)**2)
            s_ph = xi / sqrt(xi*xi + (1.0_dp - xi)**2)
            do j = 1, nTheta
                eta = (j - 1) * etastep
                if (j == 1)      eta = tinyval
                if (j == nTheta) eta = 1.0_dp - tinyval
                c_th = eta / sqrt(eta*eta + (1.0_dp - eta)**2)
                s_th = (1.0_dp - eta) / sqrt(eta*eta + (1.0_dp - eta)**2)
                do i = 1, nRadius
                    r  = 10.0_dp**(rlogminp + (i - 1) * rlogstep)
                    r3 = r * r * r
                    sc = rc3 + r3
                    rho = r * s_th
                    x = rho * c_ph
                    y = rho * s_ph
                    z = r * c_th
                    call dm_accel_nobh(x, y, z, vx, vy, vz)
                    grid(1, i, j, k) = sc * (-vx / x)
                    grid(2, i, j, k) = sc * (-vy / y)
                    grid(3, i, j, k) = sc * (-vz / z)
                end do
            end do
        end do

        call cpu_time(time2)
        print *, "  * v13 grid build time:", time2 - time1, " sec"
    end subroutine ip_setup_grid

    subroutine ip_testaccuracy(error)
        use dmpotent, only: dm_accel_nobh, bh_accel
        integer(kind=i4b), intent(out) :: error
        integer(kind=i4b) :: i, ntest
        real(kind=dp) :: r, th, ph, x, y, z, vx, vy, vz, ix, iy, iz, t1, t2, maxdiff, meandiff
        error = 0
        maxdiff = 0.0_dp
        meandiff = 0.0_dp
        ntest = 5000
        do i = 1, ntest
            r  = 10.0_dp**(rlogminp + (nradius - 1) * rlogstep * (dble(mod(i*997, ntest)) + 0.5_dp) / dble(ntest))
            th = pio2_d * (dble(mod(i*613, ntest)) + 0.5_dp) / dble(ntest)
            ph = pio2_d * (dble(mod(i*389, ntest)) + 0.5_dp) / dble(ntest)
            x = r * sin(th) * cos(ph)
            y = r * sin(th) * sin(ph)
            z = r * cos(th)
            call dm_accel_nobh(x, y, z, vx, vy, vz)
            call bh_accel(x, y, z, r*r, vx, vy, vz)
            call ip_accel(x, y, z, ix, iy, iz)
            t1 = sqrt((vx - ix)**2 + (vy - iy)**2 + (vz - iz)**2)
            t2 = sqrt(vx*vx + vy*vy + vz*vz)
            if (t2 > 0.0_dp) then
                maxdiff = max(maxdiff, t1 / t2)
                meandiff = meandiff + t1 / t2
            end if
        end do
        meandiff = meandiff / dble(ntest)
        print "(A,ES11.3,A,ES11.3)", "  * v13 accuracy test: max_err=", maxdiff, " mean_err=", meandiff
        if (maxdiff > 1.0e-2_dp .or. meandiff > 1.0e-3_dp) error = 1
    end subroutine ip_testaccuracy

    subroutine ip_accel(x, y, z, vx, vy, vz)
        use dmpotent, only: dm_accel_nobh, bh_accel
        real(kind=dp), intent(in)  :: x, y, z
        real(kind=dp), intent(out) :: vx, vy, vz
        real(kind=dp) :: r2, rval, rho, ax, ay, az, eta, xi, u_r, u_e, u_x
        real(kind=dp) :: rf, ef, xf, om_e, om_x, w00, w01, w10, w11
        real(kind=dp) :: s2, s3, cm1, c0, c1, c2, om_r, inv_sc
        real(kind=dp) :: g00(3), g01(3), g10(3), g11(3), acc(3)
        integer(kind=i4b) :: ir, ie, ix

        r2 = x*x + y*y + z*z
        if (r2 > rmin2 .and. r2 < rmax2) then
            ax = abs(x); ay = abs(y); az = abs(z)
            rho = sqrt(x*x + y*y)
            rval = sqrt(r2)
            eta = az / (az + rho)
            if (ax + ay > 0.0_dp) then
                xi = ay / (ax + ay)
            else
                xi = 0.0_dp
            end if

            u_e = eta * inv_etastep
            u_x = xi  * inv_xistep
            u_r = (0.5_dp * log(r2) - lnrminp) * inv_lnrstep

            ie = int(u_e) + 1
            if (ie >= ntheta) ie = ntheta - 1
            ix = int(u_x) + 1
            if (ix >= nphi) ix = nphi - 1
            ir = int(u_r) + 1
            if (ir >= nradius) ir = nradius - 1

            ef = u_e - dble(ie - 1)
            xf = u_x - dble(ix - 1)
            rf = u_r - dble(ir - 1)

            om_x = 1.0_dp - xf
            om_e = 1.0_dp - ef
            w00 = om_x * om_e
            w01 = om_x * ef
            w10 = xf * om_e
            w11 = xf * ef

            if (ir >= 2 .and. ir <= nradius - 2) then
                s2 = rf * rf
                s3 = s2 * rf
                cm1 = -0.5_dp * s3 +        s2 - 0.5_dp * rf
                c0  =  1.5_dp * s3 - 2.5_dp * s2 + 1.0_dp
                c1  = -1.5_dp * s3 + 2.0_dp * s2 + 0.5_dp * rf
                c2  =  0.5_dp * s3 - 0.5_dp * s2
                g00 = cm1*grid(:, ir-1, ie,   ix  ) + c0*grid(:, ir, ie,   ix  ) &
                    + c1*grid(:, ir+1, ie,   ix  ) + c2*grid(:, ir+2, ie,   ix  )
                g01 = cm1*grid(:, ir-1, ie+1, ix  ) + c0*grid(:, ir, ie+1, ix  ) &
                    + c1*grid(:, ir+1, ie+1, ix  ) + c2*grid(:, ir+2, ie+1, ix  )
                g10 = cm1*grid(:, ir-1, ie,   ix+1) + c0*grid(:, ir, ie,   ix+1) &
                    + c1*grid(:, ir+1, ie,   ix+1) + c2*grid(:, ir+2, ie,   ix+1)
                g11 = cm1*grid(:, ir-1, ie+1, ix+1) + c0*grid(:, ir, ie+1, ix+1) &
                    + c1*grid(:, ir+1, ie+1, ix+1) + c2*grid(:, ir+2, ie+1, ix+1)
                acc = w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11
            else
                om_r = 1.0_dp - rf
                g00 = om_r*grid(:, ir, ie,   ix  ) + rf*grid(:, ir+1, ie,   ix  )
                g01 = om_r*grid(:, ir, ie+1, ix  ) + rf*grid(:, ir+1, ie+1, ix  )
                g10 = om_r*grid(:, ir, ie,   ix+1) + rf*grid(:, ir+1, ie,   ix+1)
                g11 = om_r*grid(:, ir, ie+1, ix+1) + rf*grid(:, ir+1, ie+1, ix+1)
                acc = w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11
            end if

            inv_sc = -1.0_dp / (rc3 + r2 * rval)
            vx = x * acc(1) * inv_sc
            vy = y * acc(2) * inv_sc
            vz = z * acc(3) * inv_sc
        else if (r2 <= rmin2) then
            count_Rmin = count_Rmin + 1_8
            vx = -core_ax * x
            vy = -core_ay * y
            vz = -core_az * z
        else
            count_Rmax = count_Rmax + 1_8
            call dm_accel_nobh(x, y, z, vx, vy, vz)
        end if
        call bh_accel(x, y, z, r2, vx, vy, vz)
    end subroutine ip_accel

    subroutine ip_potent(x, y, z, pot)
        use dmpotent, only: dm_potent
        real(kind=dp), intent(in) :: x, y, z
        real(kind=dp), intent(out) :: pot
        call dm_potent(x, y, z, pot)
    end subroutine ip_potent

    subroutine ip_save()
        open (unit=35, file="interpolgrid_v13", status="replace", action="write", form="unformatted")
        write (unit=35) 313_i4b, nradius, ntheta, nphi
        write (unit=35) 7_i4b, etastep, xistep, rlogstep, rlogminp, rmin2, rmax2, rc3
        write (unit=35) grid(:, :, :, :)
        close (unit=35)
    end subroutine ip_save

    subroutine ip_read(error)
        integer(kind=i4b), intent(out) :: error
        integer(kind=i4b) :: t1, t2, t3, t4
        open (unit=34, file="interpolgrid_v13", status="old", position="rewind", &
              action="read", form="unformatted", iostat=error)
        if (error == 0) read (unit=34, iostat=error) t1, t2, t3, t4
        if (error /= 0 .or. t1 /= 313 .or. t2 /= nradius .or. t3 /= ntheta .or. t4 /= nphi) error = 1
        if (error == 0) read (unit=34, iostat=error) t1, etastep, xistep, rlogstep, rlogminp, rmin2, rmax2, rc3
        if (error /= 0 .or. t1 /= 7) error = 1
        if (error == 0) read (unit=34, iostat=error) grid(:, :, :, :)
        close (unit=34)
    end subroutine ip_read

end module interpolpot
"""
    (sdir / "interpolpotent.f90").write_text(ip_src)

    # --- 2. Add CONTD8_ALL6 to sub/dop853.f (100% bit-for-bit identical, 6x fewer divs, 0 ICOMP search!) ---
    dop_fn = sdir / "sub/dop853.f"
    dop_txt = dop_fn.read_text()
    contd8_all6 = """C
      SUBROUTINE CONTD8_ALL6(X,CON,YOUT)
      IMPLICIT DOUBLE PRECISION (A-H,O-Z)
      DIMENSION CON(48),YOUT(6)
      COMMON /CONDO8/XOLD,H
      S=(X-XOLD)/H
      S1=1.D0-S
      DO 10 I=1,6
        CONPAR=CON(I+24)+S*(CON(I+30)+S1*(CON(I+36)+S*CON(I+42)))
        YOUT(I)=CON(I)+S*(CON(I+6)+S1*(CON(I+12)+S*(CON(I+18)
     &          +S1*CONPAR)))
  10  CONTINUE
      RETURN
      END
"""
    if "CONTD8_ALL6" not in dop_txt:
        dop_fn.write_text(dop_txt + contd8_all6)

    # Wire CONTD8_ALL6 into SOLOUT, PLUS:
    # - Fused PSF+aperture+velbin+direct-to-bin histogramming with:
    #   (a) Orbit bbox early-out per aperture (0.000s when orbit outside aperture!)
    #   (b) Fused 1-Gaussian PSF draw ONLY for points within 6*sigma of aperture box!
    #   (c) Multiply by inv_w instead of divide by w!
    fn = sdir / "orblib_f_new_mirror.f90"
    txt = fn.read_text()

    old_solout = """                pos_t(count, 1) = CONTD8(1, XOUT, CON, ICOMP, ND)
                pos_t(count, 2) = CONTD8(2, XOUT, CON, ICOMP, ND)
                pos_t(count, 3) = CONTD8(3, XOUT, CON, ICOMP, ND)
                vel_t(count, 1) = CONTD8(4, XOUT, CON, ICOMP, ND)
                vel_t(count, 2) = CONTD8(5, XOUT, CON, ICOMP, ND)
                vel_t(count, 3) = CONTD8(6, XOUT, CON, ICOMP, ND)"""
    new_solout = """                block
                    real(kind=dp) :: y6(6)
                    call CONTD8_ALL6(XOUT, CON, y6)
                    pos_t(count, 1) = y6(1)
                    pos_t(count, 2) = y6(2)
                    pos_t(count, 3) = y6(3)
                    vel_t(count, 1) = y6(4)
                    vel_t(count, 2) = y6(5)
                    vel_t(count, 3) = y6(6)
                end block"""
    assert old_solout in txt, "old_solout not found"
    txt = txt.replace(old_solout, new_solout, 1)

    # Expose psf_single_sigma(pf) so fused histogram store can cull & draw PSF only near the box!
    old_psf_pub = "    public :: psf_gaussian, psf_needs_conv"
    new_psf_pub = "    public :: psf_gaussian, psf_needs_conv, psf_single_sigma"
    assert old_psf_pub in txt, "old_psf_pub not found"
    txt = txt.replace(old_psf_pub, new_psf_pub, 1)

    old_psf_fnc_end = "    end function psf_needs_conv"
    new_psf_fnc_end = """    end function psf_needs_conv

    real(kind=dp) function psf_single_sigma(pf)
        integer(kind=i4b), intent(in) :: pf
        ! Returns >0 if single-Gaussian PSF with sigma > 1; 0 if no PSF; -1 if MGE PSF.
        if (psf_kind(pf) == 1) then
            if (psf_sigma(1, pf) > 1.0_dp) then
                psf_single_sigma = psf_sigma(1, pf)
            else
                psf_single_sigma = 0.0_dp
            end if
        else
            psf_single_sigma = -1.0_dp
        end if
    end function psf_single_sigma"""
    assert old_psf_fnc_end in txt, "old_psf_fnc_end not found"
    txt = txt.replace(old_psf_fnc_end, new_psf_fnc_end, 1)

    # Replace histogram_boxed_store_fused with ultra-fast bbox-culled + optional inline 1-Gaussian PSF + inv_w!
    m_fused = re.search(
        r"    subroutine histogram_boxed_store_fused\(.*?\n    end subroutine histogram_boxed_store_fused",
        txt, re.S,
    )
    assert m_fused, "histogram_boxed_store_fused not found"
    new_fused = """    subroutine histogram_boxed_store_fused(ap, vec, vel1d, vel2d, psf_sig, p_xmin, p_xmax, p_ymin, p_ymax)
        use, intrinsic :: iso_fortran_env, only: int64
        use aperture, only: ap_hist_dim
        use aperture_boxed, only: aperture_boxed_params
        use binning, only: bin_type, bin_order
        integer(kind=i4b), intent(in) :: ap
        real(kind=dp), dimension(:, :), intent(in) :: vec
        real(kind=dp), dimension(:), intent(in) :: vel1d
        real(kind=dp), dimension(:, :), intent(in) :: vel2d
        real(kind=dp), intent(in) :: psf_sig, p_xmin, p_xmax, p_ymin, p_ymax
        !----------------------------------------------------------------------
        integer(kind=i4b) :: j, npts, bx, k, h_off, v1, v2, bins1, bins2
        logical :: do_bin
        real(kind=dp) :: r1, r2, sx, sy, b1, b2, idx, idy, t, q, x, y, pad
        real(kind=dp) :: rx_min, rx_max, ry_min, ry_max, c1, c2, c3, c4
        real(kind=dp) :: beg1, hend1, iw1, beg2, hend2, iw2, vv1, vv2
        integer(kind=int64), save :: s0 = 0_int64, s1 = 0_int64, s2 = 0_int64, s3 = 0_int64
        logical, save :: rng_seeded = .false.
        integer(kind=int64) :: res, tmp
        real(kind=dp) :: u1, u2, rsq, fac, ran1
        real(kind=dp), parameter :: scale53 = 1.0_dp / 9007199254740992.0_dp

        npts = size(vec, 1)
        h_n_stored(ap) = h_n_stored(ap) + npts
        call aperture_boxed_params(ap, r1, r2, sx, sy, b1, b2, idx, idy, bx)

        ! Fast rotated-bbox overlap check: skip entire 50,000-point loop if orbit misses aperture!
        pad = 7.0_dp * max(psf_sig, 0.0_dp)
        c1 = p_xmin * r1 - p_ymin * r2; c2 = p_xmin * r1 - p_ymax * r2
        c3 = p_xmax * r1 - p_ymin * r2; c4 = p_xmax * r1 - p_ymax * r2
        rx_min = min(min(c1, c2), min(c3, c4)) - sx
        rx_max = max(max(c1, c2), max(c3, c4)) - sx
        if (rx_max <= -pad .or. rx_min >= b1 + pad) return
        c1 = p_xmin * r2 + p_ymin * r1; c2 = p_xmin * r2 + p_ymax * r1
        c3 = p_xmax * r2 + p_ymin * r1; c4 = p_xmax * r2 + p_ymax * r1
        ry_min = min(min(c1, c2), min(c3, c4)) - sy
        ry_max = max(max(c1, c2), max(c3, c4)) - sy
        if (ry_max <= -pad .or. ry_min >= b2 + pad) return

        do_bin = (bin_type(ap) == 1)
        h_off = h_start(ap) - 1

        if (psf_sig > 0.0_dp) then
            ! Inline single-Gaussian PSF convolution ONLY for points within 7*sigma of aperture box!
            ! (Rotational invariance of isotropic 2D Gaussian: N(0, sig^2 I) is identical in rotated box coords!)
            if (.not. rng_seeded) then
                s0 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 1442695040888963407_int64
                s1 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 1_int64
                s2 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 3_int64
                s3 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 5_int64
                if (ior(ior(s0, s1), ior(s2, s3)) == 0_int64) s0 = 123456789_int64
                rng_seeded = .true.
            end if
            beg1 = h_beg(ap, 1); hend1 = h_end(ap, 1); iw1 = 1.0_dp / h_width(ap, 1); bins1 = h_bin(ap, 1)
            if (ap_hist_dim(ap) < 2) then
                do j = 1, npts
                    t = vec(j, 1); q = vec(j, 2)
                    x = t * r1 - q * r2 - sx
                    if (x <= -pad .or. x >= b1 + pad) cycle
                    y = t * r2 + q * r1 - sy
                    if (y <= -pad .or. y >= b2 + pad) cycle
                    do
                        res = s0 + s3; tmp = shiftl(s1, 17)
                        s2 = ieor(s2, s0); s3 = ieor(s3, s1); s1 = ieor(s1, s2); s0 = ieor(s0, s3)
                        s2 = ieor(s2, tmp); s3 = ior(shiftl(s3, 45), shiftr(s3, 19))
                        u1 = 2.0_dp * (dble(shiftr(res, 11)) * scale53) - 1.0_dp
                        res = s0 + s3; tmp = shiftl(s1, 17)
                        s2 = ieor(s2, s0); s3 = ieor(s3, s1); s1 = ieor(s1, s2); s0 = ieor(s0, s3)
                        s2 = ieor(s2, tmp); s3 = ior(shiftl(s3, 45), shiftr(s3, 19))
                        u2 = 2.0_dp * (dble(shiftr(res, 11)) * scale53) - 1.0_dp
                        rsq = u1 * u1 + u2 * u2
                        if (rsq > 0.0_dp .and. rsq < 1.0_dp) exit
                    end do
                    fac = psf_sig * sqrt(-2.0_dp * log(rsq) / rsq)
                    x = x + u1 * fac
                    if (x <= 0.0_dp .or. x >= b1) cycle
                    y = y + u2 * fac
                    if (y <= 0.0_dp .or. y >= b2) cycle
                    k = int(x * idx) + int(y * idy) * bx + 1
                    if (do_bin) then
                        k = bin_order(k, ap)
                        if (k == 0) cycle
                    end if
                    vv1 = vel1d(j)
                    if (vv1 > beg1) then
                        if (vv1 < hend1) then
                            v1 = int((vv1 - beg1) * iw1) + 1
                        else
                            v1 = bins1
                        end if
                    else
                        v1 = 1
                    end if
                    histogram(v1, h_off + k) = histogram(v1, h_off + k) + 1.0_dp
                end do
            else
                beg2 = h_beg(ap, 2); hend2 = h_end(ap, 2); iw2 = 1.0_dp / h_width(ap, 2); bins2 = h_bin(ap, 2)
                do j = 1, npts
                    t = vec(j, 1); q = vec(j, 2)
                    x = t * r1 - q * r2 - sx
                    if (x <= -pad .or. x >= b1 + pad) cycle
                    y = t * r2 + q * r1 - sy
                    if (y <= -pad .or. y >= b2 + pad) cycle
                    do
                        res = s0 + s3; tmp = shiftl(s1, 17)
                        s2 = ieor(s2, s0); s3 = ieor(s3, s1); s1 = ieor(s1, s2); s0 = ieor(s0, s3)
                        s2 = ieor(s2, tmp); s3 = ior(shiftl(s3, 45), shiftr(s3, 19))
                        u1 = 2.0_dp * (dble(shiftr(res, 11)) * scale53) - 1.0_dp
                        res = s0 + s3; tmp = shiftl(s1, 17)
                        s2 = ieor(s2, s0); s3 = ieor(s3, s1); s1 = ieor(s1, s2); s0 = ieor(s0, s3)
                        s2 = ieor(s2, tmp); s3 = ior(shiftl(s3, 45), shiftr(s3, 19))
                        u2 = 2.0_dp * (dble(shiftr(res, 11)) * scale53) - 1.0_dp
                        rsq = u1 * u1 + u2 * u2
                        if (rsq > 0.0_dp .and. rsq < 1.0_dp) exit
                    end do
                    fac = psf_sig * sqrt(-2.0_dp * log(rsq) / rsq)
                    x = x + u1 * fac
                    if (x <= 0.0_dp .or. x >= b1) cycle
                    y = y + u2 * fac
                    if (y <= 0.0_dp .or. y >= b2) cycle
                    k = int(x * idx) + int(y * idy) * bx + 1
                    if (do_bin) then
                        k = bin_order(k, ap)
                        if (k == 0) cycle
                    end if
                    vv1 = vel2d(j, 1)
                    if (vv1 > beg1) then
                        if (vv1 < hend1) then
                            v1 = int((vv1 - beg1) * iw1) + 1
                        else
                            v1 = bins1
                        end if
                    else
                        v1 = 1
                    end if
                    vv2 = vel2d(j, 2)
                    if (vv2 > beg2) then
                        if (vv2 < hend2) then
                            v2 = int((vv2 - beg2) * iw2) + 1
                        else
                            v2 = bins2
                        end if
                    else
                        v2 = 1
                    end if
                    histogram2d(v1, v2, h_off + k) = histogram2d(v1, v2, h_off + k) + 1.0_dp
                end do
            end if
            return
        end if

        if (ap_hist_dim(ap) < 2) then
            beg1 = h_beg(ap, 1); hend1 = h_end(ap, 1); iw1 = 1.0_dp / h_width(ap, 1); bins1 = h_bin(ap, 1)
            do j = 1, npts
                t = vec(j, 1); q = vec(j, 2)
                x = t * r1 - q * r2 - sx
                if (x <= 0.0_dp .or. x >= b1) cycle
                y = t * r2 + q * r1 - sy
                if (y <= 0.0_dp .or. y >= b2) cycle
                k = int(x * idx) + int(y * idy) * bx + 1
                if (do_bin) then
                    k = bin_order(k, ap)
                    if (k == 0) cycle
                end if
                vv1 = vel1d(j)
                if (vv1 > beg1) then
                    if (vv1 < hend1) then
                        v1 = int((vv1 - beg1) * iw1) + 1
                    else
                        v1 = bins1
                    end if
                else
                    v1 = 1
                end if
                histogram(v1, h_off + k) = histogram(v1, h_off + k) + 1.0_dp
            end do
        else
            beg1 = h_beg(ap, 1); hend1 = h_end(ap, 1); iw1 = 1.0_dp / h_width(ap, 1); bins1 = h_bin(ap, 1)
            beg2 = h_beg(ap, 2); hend2 = h_end(ap, 2); iw2 = 1.0_dp / h_width(ap, 2); bins2 = h_bin(ap, 2)
            do j = 1, npts
                t = vec(j, 1); q = vec(j, 2)
                x = t * r1 - q * r2 - sx
                if (x <= 0.0_dp .or. x >= b1) cycle
                y = t * r2 + q * r1 - sy
                if (y <= 0.0_dp .or. y >= b2) cycle
                k = int(x * idx) + int(y * idy) * bx + 1
                if (do_bin) then
                    k = bin_order(k, ap)
                    if (k == 0) cycle
                end if
                vv1 = vel2d(j, 1)
                if (vv1 > beg1) then
                    if (vv1 < hend1) then
                        v1 = int((vv1 - beg1) * iw1) + 1
                    else
                        v1 = bins1
                    end if
                else
                    v1 = 1
                end if
                vv2 = vel2d(j, 2)
                if (vv2 > beg2) then
                    if (vv2 < hend2) then
                        v2 = int((vv2 - beg2) * iw2) + 1
                    else
                        v2 = bins2
                    end if
                else
                    v2 = 1
                end if
                histogram2d(v1, v2, h_off + k) = histogram2d(v1, v2, h_off + k) + 1.0_dp
            end do
        end if
    end subroutine histogram_boxed_store_fused"""
    txt = txt[:m_fused.start()] + new_fused + txt[m_fused.end():]

    # Update run() to pass orbit bbox + psf_single_sigma!
    old_run_use = "use psf, only: psf_n, psf_gaussian, psf_needs_conv"
    new_run_use = "use psf, only: psf_n, psf_gaussian, psf_needs_conv, psf_single_sigma"
    assert old_run_use in txt, "old_run_use not found"
    txt = txt.replace(old_run_use, new_run_use, 1)

    old_run_loop = """                    do i = 1, psf_n
                        if (psf_needs_conv(i)) then
                            call psf_gaussian(i, proj, vec_gauss)
                            do ap = 1, aperture_n
                                if (i == aperture_psf(ap)) then
                                    call histogram_boxed_store_fused(ap, vec_gauss, losvel, vel2d)
                                end if
                            end do
                        else
                            do ap = 1, aperture_n
                                if (i == aperture_psf(ap)) then
                                    call histogram_boxed_store_fused(ap, proj, losvel, vel2d)
                                end if
                            end do
                        end if
                    end do"""
    new_run_loop = """                    block
                        real(kind=dp) :: p_xmin, p_xmax, p_ymin, p_ymax, psig
                        p_xmin = minval(proj(:, 1)); p_xmax = maxval(proj(:, 1))
                        p_ymin = minval(proj(:, 2)); p_ymax = maxval(proj(:, 2))
                        do i = 1, psf_n
                            psig = psf_single_sigma(i)
                            if (psig >= 0.0_dp) then
                                do ap = 1, aperture_n
                                    if (i == aperture_psf(ap)) then
                                        call histogram_boxed_store_fused(ap, proj, losvel, vel2d, &
                                            psig, p_xmin, p_xmax, p_ymin, p_ymax)
                                    end if
                                end do
                            else
                                call psf_gaussian(i, proj, vec_gauss)
                                do ap = 1, aperture_n
                                    if (i == aperture_psf(ap)) then
                                        call histogram_boxed_store_fused(ap, vec_gauss, losvel, vel2d, &
                                            0.0_dp, -1.0e99_dp, 1.0e99_dp, -1.0e99_dp, 1.0e99_dp)
                                    end if
                                end do
                            end if
                        end do
                    end block"""
    assert old_run_loop in txt, "old_run_loop not found"
    txt = txt.replace(old_run_loop, new_run_loop, 1)

    fn.write_text(txt)

def build_exe(sdir: Path) -> Path:
    r = subprocess.run(["make", "-j8", "orblib_new_mirror"], cwd=sdir,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        print(f"BUILD FAILED in {sdir}:\n{r.stdout}")
        raise SystemExit(1)
    return sdir / "orblib_new_mirror"

def run_case(exe: Path, in_file: Path):
    for f in (CDIR / "out").glob("*"):
        f.unlink()
    t0 = time.monotonic()
    r = subprocess.run([str(exe)], cwd=CDIR, stdin=open(in_file),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.monotonic() - t0
    if r.returncode != 0:
        print(f"RUN FAILED {in_file.name}:\n" + "\n".join(r.stdout.splitlines()[-25:]))
        raise SystemExit(1)
    orbit_t = sum(float(m.group(1)) for m in re.finditer(r"Time spent one orbit:\s+([0-9.E+-]+)", r.stdout))
    ret = len(re.findall(r"Energy not conserved|retry", r.stdout, re.I))
    acc_lines = [l.strip() for l in r.stdout.splitlines() if "v13 " in l]
    return orbit_t, dt, ret, acc_lines

def main():
    s_v13 = ROOT / "src_v13_champion"
    copy_src(SRC_V10, s_v13)
    patch_v13(s_v13, 256, 48, 48)
    exe = build_exe(s_v13)
    print("Built v13_champion:", exe)

    # Also build/symlink helper legacy binaries so DYNAMITE legacy_settings.directory works standalone!
    ref_leg = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran")
    for b in ("orbitstart", "triaxmass", "triaxmassbin", "triaxnnls_CRcut", "triaxnnls_noCRcut"):
        src_b = ref_leg / b
        dst_b = s_v13 / b
        if src_b.exists() and not dst_b.exists():
            os.symlink(src_b, dst_b)

    ig = CDIR / "interpolgrid_v13"
    if ig.exists():
        ig.unlink()
    print("\n=== 1. v13_champion (256x48x48 = 14.2 MB) grid build + accuracy ===")
    _, dt_warm, _, acc_lines = run_case(exe, CDIR / "infil/run_sw_v9_t15.in")
    for l in acc_lines:
        print(" ", l)
    print(f"  interpolgrid_v13 size = {ig.stat().st_size / 1e6:.2f} MB, total wall w/ build = {dt_warm:.2f}s")

    print("\n=== 2. Head-to-head m71k_s13 (base = 246.15s) ===")
    t13, dt13, ret13, _ = run_case(exe, CDIR / "infil/run_v9_rc_s13.in")
    print(f"  v13_champion  : calc={t13:6.2f}s ({246.15/t13:5.2f}x vs base!), wall={dt13:6.2f}s, ret={ret13}")

    base_b = {2: 34.08, 7: 47.69, 12: 100.88, 16: 25.23, 22: 7.36, 28: 6.00}
    base_t = {5: 3.54, 15: 3.70, 25: 3.81}
    print("\n=== 3. Full-library sweep on m71k (5 start pts/shell) ===")
    tb_sum = tt_sum = 0.0
    for sh in [2, 7, 12, 16, 22, 28]:
        t, _, ret, _ = run_case(exe, CDIR / f"infil/run_sw_v9_b{sh}.in")
        tb_sum += t
        print(f"  box  s{sh:02d}: base={base_b[sh]:6.2f}s -> v13={t:5.2f}s  ({base_b[sh]/t:5.2f}x, ret={ret})")
    for sh in [5, 15, 25]:
        t, _, ret, _ = run_case(exe, CDIR / f"infil/run_sw_v9_t{sh}.in")
        tt_sum += t
        print(f"  tube s{sh:02d}: base={base_t[sh]:6.2f}s -> v13={t:5.2f}s  ({base_t[sh]/t:5.2f}x, ret={ret})")
    bh = tb_sum * 500.0 / 3600.0
    th = tt_sum * 1000.0 / 3600.0
    print(f"\n  v13_champion FULL m71k: Boxes={bh:.2f} h ({30.73/bh:.2f}x)  Tubes={th:.2f} h ({3.07/th:.2f}x)  TOTAL={bh+th:.2f} h ({33.80/(bh+th):.2f}x pure CPU vs base!)")

if __name__ == "__main__":
    main()
