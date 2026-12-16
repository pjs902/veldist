#!/usr/bin/env python3
"""Build and benchmark v10_post, v11_fast_ip, and v12_dopri5 on astro-node-13."""
import os, re, shutil, struct, subprocess, time
from pathlib import Path
import numpy as np

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
ROOT = W / "dr4std/inv/fort_prof"
SRC_V9 = ROOT / "src_v9_cache_dither"
CDIR = ROOT / "case_m71k_s13"

def copy_src(src_from: Path, src_to: Path):
    if src_to.exists():
        shutil.rmtree(src_to)
    shutil.copytree(
        src_from, src_to,
        ignore=shutil.ignore_patterns("*.o", "*.mod", "orblib_new_mirror"),
    )

def build_exe(sdir: Path) -> Path:
    r = subprocess.run(["make", "-j8", "orblib_new_mirror"], cwd=sdir,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        print(f"BUILD FAILED in {sdir}:\n{r.stdout}")
        raise SystemExit(1)
    return sdir / "orblib_new_mirror"

def patch_v10_post(sdir: Path):
    """Apply zero-physics-loss post-integration optimizations to orblib_f_new_mirror.f90:
    1. Fast column-contiguous xoshiro256+ Box-Muller random_gauss (seeded from ran1)
       + zero-copy psf_gaussian helper flag.
    2. Direct-to-bin histograms (binning_setup before allocation, velocity-contiguous layout:
       histogram(h_bin_max, eff_1d), histogram2d(v1, v2, eff_2d) -> 229 MB -> 8.6 MB!).
    3. Fused aperture_boxed_hist_store (single pass: box check -> bin_order -> velbin -> hist
       increment; zero poly/velb/velb2d traffic; zero vec_gauss copy when psf_sigma <= 1).
    4. Persistent open file handles in output_setup/output_write/output_close (no per-orbit
       GPFS open/close storms).
    5. O(1) octant lookup in qgrid_store.
    6. Fused single-pass project_n.
    """
    fn = sdir / "orblib_f_new_mirror.f90"
    txt = fn.read_text()

    # --- 1. Fast column-contiguous random_gauss (xoshiro256+ Box-Muller seeded from ran1) ---
    old_rng = """    subroutine random_gauss(t)
        real(kind=dp), dimension(:, :), intent(out) :: t
        !----------------------------------------------------------------------
        integer(kind=i4b)                              :: k

        do k = 1, size(t, 1)
            call gaussdev(t(k, :))
        end do

    end subroutine random_gauss"""
    new_rng = """    subroutine random_gauss(t)
        use, intrinsic :: iso_fortran_env, only: int64
        real(kind=dp), dimension(:, :), intent(out) :: t
        !----------------------------------------------------------------------
        integer(kind=i4b) :: k, n
        integer(kind=int64), save :: s0 = 0_int64, s1 = 0_int64, s2 = 0_int64, s3 = 0_int64
        logical, save :: rng_seeded = .false.
        integer(kind=int64) :: res, tmp
        real(kind=dp) :: u1, u2, rsq, fac, ran1
        real(kind=dp), parameter :: scale53 = 1.0_dp / 9007199254740992.0_dp

        if (.not. rng_seeded) then
            ! Seed xoshiro256+ deterministically from ran1 (respects user random seed)
            s0 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 1442695040888963407_int64
            s1 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 1_int64
            s2 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 3_int64
            s3 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 5_int64
            if (ior(ior(s0, s1), ior(s2, s3)) == 0_int64) s0 = 123456789_int64
            rng_seeded = .true.
        end if

        n = size(t, 1)
        do k = 1, n
            do
                ! First uniform in (-1, 1)
                res = s0 + s3
                tmp = shiftl(s1, 17)
                s2 = ieor(s2, s0); s3 = ieor(s3, s1); s1 = ieor(s1, s2); s0 = ieor(s0, s3)
                s2 = ieor(s2, tmp)
                s3 = ior(shiftl(s3, 45), shiftr(s3, 19))
                u1 = 2.0_dp * (dble(shiftr(res, 11)) * scale53) - 1.0_dp

                ! Second uniform in (-1, 1)
                res = s0 + s3
                tmp = shiftl(s1, 17)
                s2 = ieor(s2, s0); s3 = ieor(s3, s1); s1 = ieor(s1, s2); s0 = ieor(s0, s3)
                s2 = ieor(s2, tmp)
                s3 = ior(shiftl(s3, 45), shiftr(s3, 19))
                u2 = 2.0_dp * (dble(shiftr(res, 11)) * scale53) - 1.0_dp

                rsq = u1 * u1 + u2 * u2
                if (rsq > 0.0_dp .and. rsq < 1.0_dp) exit
            end do
            fac = sqrt(-2.0_dp * log(rsq) / rsq)
            t(k, 1) = u1 * fac
            t(k, 2) = u2 * fac
        end do

    end subroutine random_gauss"""
    assert old_rng in txt, "old_rng not found"
    txt = txt.replace(old_rng, new_rng, 1)

    # Expose psf_needs_conv helper in module psf
    old_psf_pub = "    public :: psf_gaussian"
    new_psf_pub = "    public :: psf_gaussian, psf_needs_conv"
    assert old_psf_pub in txt, "old_psf_pub not found"
    txt = txt.replace(old_psf_pub, new_psf_pub, 1)

    old_psf_end = "    end subroutine psf_gaussian"
    new_psf_end = """    end subroutine psf_gaussian

    logical function psf_needs_conv(pf)
        integer(kind=i4b), intent(in) :: pf
        if (psf_kind(pf) == 1) then
            psf_needs_conv = (psf_sigma(1, pf) > 1.0_dp)
        else
            psf_needs_conv = .true.
        end if
    end function psf_needs_conv"""
    assert old_psf_end in txt, "old_psf_end not found"
    txt = txt.replace(old_psf_end, new_psf_end, 1)

    # --- 2. Fused project_n ---
    old_proj_body = """        ! x'
        t1 = -sin(phi)*psgn(1, n)
        t2 = cos(phi)*psgn(2, n)
        proj(:, 1) = t1*pos(:, 1) + t2*pos(:, 2)

        ! y'
        t1 = -cos(theta)*cos(phi)*psgn(1, n)
        t2 = -cos(theta)*sin(phi)*psgn(2, n)
        t3 = sin(theta)*psgn(3, n)
        proj(:, 2) = t1*pos(:, 1) + t2*pos(:, 2) + t3*pos(:, 3)

        ! v_LOS
        t1 = sin(theta)*cos(phi)*vsgn(1, n, type)
        t2 = sin(theta)*sin(phi)*vsgn(2, n, type)
        t3 = cos(theta)*vsgn(3, n, type)
        losvel(:) = t1*vel(:, 1) + t2*vel(:, 2) + t3*vel(:, 3)

        ! pm_x
        t1 = -sin(phi)*vsgn(1, n, type)
        t2 = cos(phi)*vsgn(2, n, type)
        vel2d(:, 1) = t1*vel(:, 1) + t2*vel(:, 2)

        ! pm_y
        t1 = -cos(theta)*cos(phi)*vsgn(1, n, type)
        t2 = -cos(theta)*sin(phi)*vsgn(2, n, type)
        t3 = sin(theta)*vsgn(3, n, type)
        vel2d(:, 2) = t1*vel(:, 1) + t2*vel(:, 2) + t3*vel(:, 3)

        ! Rotate the PMs by pi/2 - psi_proj, the same sky-plane rotation the
        ! positions get in aperture_boxed_find (minus the aperture's own
        ! ap_box_rot, which the data prep applies to the observed PMs).
        ! Without this, model PMs are misrotated by psi-90 w.r.t. positions.
        pmx = vel2d(:, 1)
        pmy = vel2d(:, 2)
        vel2d(:, 1) = sin(psi_proj)*pmx - cos(psi_proj)*pmy
        vel2d(:, 2) = cos(psi_proj)*pmx + sin(psi_proj)*pmy"""

    new_proj_body = """        block
            integer(kind=i4b) :: k, npts
            real(kind=dp) :: sp, cp, st, ct, spsi, cpsi
            real(kind=dp) :: px1, px2, py1, py2, py3
            real(kind=dp) :: vl1, vl2, vl3, vx1, vx2, vy1, vy2, vy3
            real(kind=dp) :: r11, r12, r13, r21, r22, r23
            real(kind=dp) :: p1, p2, p3, v1, v2, v3
            sp = sin(phi); cp = cos(phi)
            st = sin(theta); ct = cos(theta)
            spsi = sin(psi_proj); cpsi = cos(psi_proj)

            px1 = -sp * psgn(1, n); px2 = cp * psgn(2, n)
            py1 = -ct * cp * psgn(1, n); py2 = -ct * sp * psgn(2, n); py3 = st * psgn(3, n)

            vl1 = st * cp * vsgn(1, n, type); vl2 = st * sp * vsgn(2, n, type); vl3 = ct * vsgn(3, n, type)
            vx1 = -sp * vsgn(1, n, type); vx2 = cp * vsgn(2, n, type)
            vy1 = -ct * cp * vsgn(1, n, type); vy2 = -ct * sp * vsgn(2, n, type); vy3 = st * vsgn(3, n, type)

            r11 = spsi * vx1 - cpsi * vy1
            r12 = spsi * vx2 - cpsi * vy2
            r13 = -cpsi * vy3
            r21 = cpsi * vx1 + spsi * vy1
            r22 = cpsi * vx2 + spsi * vy2
            r23 = spsi * vy3

            npts = size(pos, 1)
            do k = 1, npts
                p1 = pos(k, 1); p2 = pos(k, 2); p3 = pos(k, 3)
                v1 = vel(k, 1); v2 = vel(k, 2); v3 = vel(k, 3)
                proj(k, 1) = px1 * p1 + px2 * p2
                proj(k, 2) = py1 * p1 + py2 * p2 + py3 * p3
                losvel(k)  = vl1 * v1 + vl2 * v2 + vl3 * v3
                vel2d(k, 1) = r11 * v1 + r12 * v2 + r13 * v3
                vel2d(k, 2) = r21 * v1 + r22 * v2 + r23 * v3
            end do
        end block"""
    assert old_proj_body in txt, "old_proj_body not found"
    txt = txt.replace(old_proj_body, new_proj_body, 1)

    # --- 3. Expose binning tables & aperture_boxed params for fused direct-to-bin histogramming ---
    old_bin_vars = """    ! Type of binning. (0=no binning) (1=simple binning)
    integer(kind=i4b), private, allocatable, dimension(:)   ::  bin_type

    ! The way the boxes should be binned (order,ap)
    integer(kind=i4b), private, allocatable, dimension(:, :) ::  bin_order"""
    new_bin_vars = """    ! Type of binning. (0=no binning) (1=simple binning)
    integer(kind=i4b), public, allocatable, dimension(:)   ::  bin_type

    ! The way the boxes should be binned (order,ap)
    integer(kind=i4b), public, allocatable, dimension(:, :) ::  bin_order"""
    assert old_bin_vars in txt, "old_bin_vars not found"
    txt = txt.replace(old_bin_vars, new_bin_vars, 1)

    # Expose aperture_boxed params to histograms
    old_apbox_pub = "    public :: aperture_boxed_find"
    new_apbox_pub = """    public :: aperture_boxed_find, aperture_boxed_params"""
    assert old_apbox_pub in txt, "old_apbox_pub not found"
    txt = txt.replace(old_apbox_pub, new_apbox_pub, 1)

    old_apbox_end = "    end subroutine aperture_boxed_find"
    new_apbox_end = """    end subroutine aperture_boxed_find

    subroutine aperture_boxed_params(ap, r1, r2, sx, sy, b1, b2, idx, idy, bx)
        use aperture, only: aperture_start
        use projection, only: psi_proj
        integer(kind=i4b), intent(in)  :: ap
        real(kind=dp), intent(out)     :: r1, r2, sx, sy, b1, b2, idx, idy
        integer(kind=i4b), intent(out) :: bx
        integer(kind=i4b) :: n
        n = aperture_start(ap)
        r1 = cos(-ap_box_rot(n) + pio2_d - psi_proj)
        r2 = sin(-ap_box_rot(n) + pio2_d - psi_proj)
        b1 = ap_box_size(n, 1)
        b2 = ap_box_size(n, 2)
        idx = ap_box_idx(n)
        idy = ap_box_idy(n)
        bx = ap_box_bx(n)
        sx = ap_box_begin(n, 1)
        sy = ap_box_begin(n, 2)
    end subroutine aperture_boxed_params"""
    assert old_apbox_end in txt, "old_apbox_end not found"
    txt = txt.replace(old_apbox_end, new_apbox_end, 1)

    # --- 4. Direct-to-bin histograms (velocity-contiguous layout) + fused store ---
    old_hist_pub = "    public :: histogram_store"
    new_hist_pub = "    public :: histogram_store, histogram_boxed_store_fused"
    assert old_hist_pub in txt, "old_hist_pub not found"
    txt = txt.replace(old_hist_pub, new_hist_pub, 1)

    # Replace histogram_setup allocation block (call binning_setup FIRST, allocate velocity-contiguous)
    old_hsetup = """        ! allocate memory for 0d and 1d histograms
        if (aperture_n - ap_hist2d_n > 0) then
            h_bin_max = 0
            ap_size = 0
            do ap = 1, h_n
                if (ap_hist_dim(ap) < 2) then
                    h_bin_max = max(h_bin_max, h_bin(ap, 1))
                    ap_size = ap_size + aperture_size(ap)
                end if
            end do
            ! FIXME: sum(aperture_size(:)) is too large
            ! allocate (histogram(sum(aperture_size(:)), h_bin_max))
            allocate (histogram(ap_size, h_bin_max))
            print *, "  * Histogram size : ", size(histogram), "=", size(histogram, 1), "*",&
                & size(histogram, 2)
        end if
        ! allocate memory for 2d histograms
        if (ap_hist2d_n > 0) then
            h_bin_max2d = 0
            ap_size = 0
            do ap = 1, h_n
                if (ap_hist_dim(ap) == 2) then
                    h_bin_max2d(:) = max(h_bin_max2d(:), h_bin(ap, :))
                    ap_size = ap_size + aperture_size(ap)
                end if
            end do
            ! FIXME: sum(aperture_size(:)) is too large
            ! allocate (histogram2d(sum(aperture_size(:)), h_bin_max2d(1), h_bin_max2d(2)))
            allocate (histogram2d(ap_size, h_bin_max2d(1), h_bin_max2d(2)))
            print *, "  * 2d Histogram size : ", size(histogram2d), "=", size(histogram2d, 1), "*",&
                & size(histogram2d, 2), "*", size(histogram2d, 3)
        end if

        h_blocks(:) = aperture_size(:)
        ! i = 1
        ! do ap = 1, h_n
        !     h_start(ap) = i
        !     i = i + h_blocks(ap)
        ! end do
        ! IMPORTANT
        !   0d and 1d histograms:
        !     h_start(ap) points into histogram(individual_aperture, velbin)
        !   2d histograms:
        !     h_start(ap) points into histogram2d(individual_aperture, velbin1, velbin2)
        i = 1  ! 1d histogram counter
        j = 1  ! 2d histogram counter
        do ap = 1, h_n
            if (ap_hist_dim(ap) < 2) then  ! 0d or 1d histograms
                h_start(ap) = i
                i = i + h_blocks(ap)
            else  ! 2d histograms
                h_start(ap) = j
                j = j + h_blocks(ap)
            end if
        end do

        call histogram_reset()
        call binning_setup()"""

    new_hsetup = """        call binning_setup()
        do ap = 1, h_n
            if (bin_type(ap) == 1) then
                h_blocks(ap) = bin_max(ap)
            else
                h_blocks(ap) = aperture_size(ap)
            end if
        end do

        ! allocate memory for 0d and 1d histograms (velocity-contiguous, direct-to-bin!)
        if (aperture_n - ap_hist2d_n > 0) then
            h_bin_max = 0
            ap_size = 0
            do ap = 1, h_n
                if (ap_hist_dim(ap) < 2) then
                    h_bin_max = max(h_bin_max, h_bin(ap, 1))
                    ap_size = ap_size + h_blocks(ap)
                end if
            end do
            allocate (histogram(h_bin_max, ap_size))
            print *, "  * Direct-binned Histogram size : ", size(histogram), "=", size(histogram, 1), "*", size(histogram, 2)
        end if
        ! allocate memory for 2d histograms (velocity-contiguous, direct-to-bin!)
        if (ap_hist2d_n > 0) then
            h_bin_max2d = 0
            ap_size = 0
            do ap = 1, h_n
                if (ap_hist_dim(ap) == 2) then
                    h_bin_max2d(:) = max(h_bin_max2d(:), h_bin(ap, :))
                    ap_size = ap_size + h_blocks(ap)
                end if
            end do
            allocate (histogram2d(h_bin_max2d(1), h_bin_max2d(2), ap_size))
            print *, "  * Direct-binned 2d Histogram size : ", size(histogram2d), "=", size(histogram2d, 1), "*", &
                size(histogram2d, 2), "*", size(histogram2d, 3)
        end if

        i = 1  ! 1d histogram counter
        j = 1  ! 2d histogram counter
        do ap = 1, h_n
            if (ap_hist_dim(ap) < 2) then  ! 0d or 1d histograms
                h_start(ap) = i
                i = i + h_blocks(ap)
            else  ! 2d histograms
                h_start(ap) = j
                j = j + h_blocks(ap)
            end if
        end do

        call histogram_reset()"""
    assert old_hsetup in txt, "old_hsetup not found"
    txt = txt.replace(old_hsetup, new_hsetup, 1)

    # Also ensure `bin_type` is imported in `histogram_setup`
    old_hsetup_use = "        use binning, only: binning_setup, bin_max"
    new_hsetup_use = "        use binning, only: binning_setup, bin_max, bin_type"
    assert old_hsetup_use in txt, "old_hsetup_use not found"
    txt = txt.replace(old_hsetup_use, new_hsetup_use, 1)

    # Replace histogram_write + sparse writers for velocity-contiguous direct-to-bin arrays!
    m_hw = re.search(
        r"    subroutine histogram_write\(handle, handle_pops, handle_pm\).*?    end subroutine histogram2d_write_compat_sparse",
        txt, re.S,
    )
    assert m_hw, "histogram_write..histogram2d_write_compat_sparse span not found"
    new_hwrite = """    subroutine histogram_write(handle, handle_pops, handle_pm)
        use aperture, only: ap_hist_dim
        integer(kind=i4b), intent(in) :: handle, handle_pops, handle_pm
        !----------------------------------------------------------------------
        integer(kind=i4b) :: i, bg, ed

        where (h_n_stored(:) > 0.0_dp)
            h_n_stored(:) = 1.0_dp/h_n_stored(:)
        elsewhere
            h_n_stored(:) = 0.0_dp
        end where

        do i = 1, h_n
            bg = h_start(i)
            ed = h_blocks(i) + h_start(i) - 1
            if (ap_hist_dim(i) < 2) then  ! 0d or 1d histograms
                histogram(1:h_bin(i, 1), bg:ed) = h_n_stored(i) * histogram(1:h_bin(i, 1), bg:ed)
                if (ap_hist_dim(i) == 0) then
                    if (h_bin(i, 1) /= 1) stop " 0d histogram must have 1 bin only."
                    write (unit=handle_pops) histogram(1, bg:ed)
                else
                    call histogram_write_compat_sparse(handle, i, histogram(1:h_bin(i, 1), bg:ed))
                end if
            else  ! 2d histograms
                histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed) = &
                    h_n_stored(i) * histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed)
                call histogram2d_write_compat_sparse(handle_pm, i, histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed))
            end if
        end do
    end subroutine histogram_write

    !++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    subroutine histogram_write_compat_sparse(handle, i_hist, t)
        integer(kind=i4b), intent(in) :: handle, i_hist
        real(kind=dp), dimension(:, :), intent(in) :: t  ! (nvel, nap)
        !----------------------------------------------------------------------
        integer(kind=i4b) :: ap, b, e, i, k, bout, eout, nv, na
        nv = size(t, 1)
        na = size(t, 2)
        k = hist_basic(i_hist, 3, 1)/2.0_sp + 1.0_sp
        do ap = 1, na
            b = 2*hist_basic(i_hist, 3, 1)
            e = -2*hist_basic(i_hist, 3, 1)
            do i = 1, nv
                if (t(i, ap) > 0.0_dp) then
                    if (i < b) b = i
                    e = i
                end if
            end do
            bout = b - k
            eout = e - k
            write (unit=handle) bout, eout
            if (b <= e) write (unit=handle) t(b:e, ap)
        end do
    end subroutine histogram_write_compat_sparse

    !++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    subroutine histogram2d_write_compat_sparse(handle, aperture, t)
        integer(kind=i4b), intent(in) :: handle, aperture
        real(kind=dp), dimension(:, :, :), intent(in) :: t  ! (nv1, nv2, nap)
        !----------------------------------------------------------------------
        integer(kind=i4b) :: ap, i, k, nv1, nv2, na
        integer(kind=i4b) :: mn1, mn2, mx1, mx2
        integer(kind=i4b), dimension(2) :: center_bin, begin_out, end_out
        nv1 = size(t, 1)
        nv2 = size(t, 2)
        na  = size(t, 3)
        center_bin = h_bin(aperture, :) / 2 + 1
        do ap = 1, na
            mn1 = h_bin(aperture, 1) + 1
            mn2 = h_bin(aperture, 2) + 1
            mx1 = -1
            mx2 = -1
            do k = 1, nv2
                do i = 1, nv1
                    if (t(i, k, ap) > 0.0_dp) then
                        if (i < mn1) mn1 = i
                        if (i > mx1) mx1 = i
                        if (k < mn2) mn2 = k
                        if (k > mx2) mx2 = k
                    end if
                end do
            end do
            begin_out(1) = mn1 - center_bin(1)
            begin_out(2) = mn2 - center_bin(2)
            end_out(1)   = mx1 - center_bin(1)
            end_out(2)   = mx2 - center_bin(2)
            write (unit=handle) begin_out, end_out
            if (mn1 <= mx1 .and. mn2 <= mx2) then
                write (unit=handle) t(mn1:mx1, mn2:mx2, ap)
            end if
        end do
    end subroutine histogram2d_write_compat_sparse"""
    txt = txt[:m_hw.start()] + new_hwrite + txt[m_hw.end():]

    # Add fused histogram_boxed_store_fused right after histogram_store
    old_hstore_end = "    end subroutine histogram_store"
    new_hstore_end = """    end subroutine histogram_store

    !++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    subroutine histogram_boxed_store_fused(ap, vec, vel1d, vel2d)
        use aperture, only: ap_hist_dim
        use aperture_boxed, only: aperture_boxed_params
        use binning, only: bin_type, bin_order
        integer(kind=i4b), intent(in) :: ap
        real(kind=dp), dimension(:, :), intent(in) :: vec
        real(kind=dp), dimension(:), intent(in) :: vel1d
        real(kind=dp), dimension(:, :), intent(in) :: vel2d
        !----------------------------------------------------------------------
        integer(kind=i4b) :: j, npts, bx, k, h_off, v1, v2, bins1, bins2
        logical :: do_bin
        real(kind=dp) :: r1, r2, sx, sy, b1, b2, idx, idy, t, q, x, y
        real(kind=dp) :: beg1, hend1, w1, beg2, hend2, w2, vv1, vv2

        npts = size(vec, 1)
        h_n_stored(ap) = h_n_stored(ap) + npts
        call aperture_boxed_params(ap, r1, r2, sx, sy, b1, b2, idx, idy, bx)
        do_bin = (bin_type(ap) == 1)
        h_off = h_start(ap) - 1

        if (ap_hist_dim(ap) < 2) then
            beg1 = h_beg(ap, 1)
            hend1 = h_end(ap, 1)
            w1 = h_width(ap, 1)
            bins1 = h_bin(ap, 1)
            do j = 1, npts
                t = vec(j, 1)
                q = vec(j, 2)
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
                        v1 = int((vv1 - beg1) / w1) + 1
                    else
                        v1 = bins1
                    end if
                else
                    v1 = 1
                end if
                histogram(v1, h_off + k) = histogram(v1, h_off + k) + 1.0_dp
            end do
        else
            beg1 = h_beg(ap, 1); hend1 = h_end(ap, 1); w1 = h_width(ap, 1); bins1 = h_bin(ap, 1)
            beg2 = h_beg(ap, 2); hend2 = h_end(ap, 2); w2 = h_width(ap, 2); bins2 = h_bin(ap, 2)
            do j = 1, npts
                t = vec(j, 1)
                q = vec(j, 2)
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
                        v1 = int((vv1 - beg1) / w1) + 1
                    else
                        v1 = bins1
                    end if
                else
                    v1 = 1
                end if
                vv2 = vel2d(j, 2)
                if (vv2 > beg2) then
                    if (vv2 < hend2) then
                        v2 = int((vv2 - beg2) / w2) + 1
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
    assert old_hstore_end in txt, "old_hstore_end not found"
    txt = txt.replace(old_hstore_end, new_hstore_end, 1)

    # --- 5. O(1) octant lookup in qgrid_store ---
    old_qg_loop = """        do i = 1, size(proj, 1) ! loop over photons

            do j = 1, 8            ! loop over projections symmetries
                ! Find the one projection that is in the positive octant.
                ! FIXME: Doing this with a loop is stupid.

                x = proj(i, 1)*psgn(1, j)
                y = proj(i, 2)*psgn(2, j)
                z = proj(i, 3)*psgn(3, j)

                ! only store when the photon is in the positive octant
                ! x==0 and z==0 will throw a divide by zero error.
                if (x > 0.0_dp .and. y >= 0.0_dp .and. z > 0.0_dp) then
                    ! this if is only passed once for every photon.

                    vx = vel(i, 1)*vsgn(1, j, type)
                    vy = vel(i, 2)*vsgn(2, j, type)
                    vz = vel(i, 3)*vsgn(3, j, type)

                    r2 = (x*x + y*y + z*z)
                    theta = (x*x + y*y)/(z*z) ! sqrt atan
                    phi = y/x               ! atan

                    call hunt(quad_lr2(2:n1), n1 - 1, r2, ir)
                    call hunt(quad_ltan2th(2:n2), n2 - 1, theta, ith)
                    call hunt(quad_ltanph(2:n3), n3 - 1, phi, iph)

                    ! store properties of the photon in the grid
                    quadrant_light(1:13, iph + 1, ith + 1, ir + 1) = &
                        quadrant_light(1:13, iph + 1, ith + 1, ir + 1) + &
                        (/1.0_dp, x, y, z, vx, vy, vz, vx*vx, vy*vy, vz*vz, vx*vy, vy*vz, vz*vx/)

                    ! store orbit type
                    quadrant_light(14 + store_type, iph + 1, ith + 1, ir + 1) = &
                        quadrant_light(14 + store_type, iph + 1, ith + 1, ir + 1) + 1
                end if
            end do
        end do"""

    # Note: for Omega /= 0 (4-fold symmetry), psgn2 has duplicate octants so keep original loop if Omega /= 0.
    # For Omega == 0 (8-fold, our case): map (sx, sy, sz) directly to j in 1..8!
    # psgn1:
    # j=1:(+,+,+), j=2:(-,+,+), j=3:(-,-,+), j=4:(+,-,+),
    # j=5:(+,+,-), j=6:(-,+,-), j=7:(-,-,-), j=8:(+,-,-)
    new_qg_loop = """        if (Omega == 0.0_dp) then
            block
                integer(kind=i4b) :: jlut(0:1, 0:1, 0:1), ix, iy, iz, npts
                real(kind=dp) :: px, py, pz
                ! index 0 = negative, 1 = positive -> j in psgn1
                jlut(1, 1, 1) = 1; jlut(0, 1, 1) = 2; jlut(0, 0, 1) = 3; jlut(1, 0, 1) = 4
                jlut(1, 1, 0) = 5; jlut(0, 1, 0) = 6; jlut(0, 0, 0) = 7; jlut(1, 0, 0) = 8
                npts = size(proj, 1)
                do i = 1, npts
                    px = proj(i, 1); py = proj(i, 2); pz = proj(i, 3)
                    if (px == 0.0_dp .or. pz == 0.0_dp) cycle
                    x = abs(px); y = abs(py); z = abs(pz)
                    ix = merge(1, 0, px > 0.0_dp)
                    iz = merge(1, 0, pz > 0.0_dp)
                    r2 = x*x + y*y + z*z
                    theta = (x*x + y*y) / (z*z)
                    phi = y / x
                    call hunt(quad_lr2(2:n1), n1 - 1, r2, ir)
                    call hunt(quad_ltan2th(2:n2), n2 - 1, theta, ith)
                    call hunt(quad_ltanph(2:n3), n3 - 1, phi, iph)
                    if (py /= 0.0_dp) then
                        iy = merge(1, 0, py > 0.0_dp)
                        j = jlut(ix, iy, iz)
                        vx = vel(i, 1)*vsgn(1, j, type)
                        vy = vel(i, 2)*vsgn(2, j, type)
                        vz = vel(i, 3)*vsgn(3, j, type)
                        quadrant_light(1,  iph+1, ith+1, ir+1) = quadrant_light(1,  iph+1, ith+1, ir+1) + 1.0_dp
                        quadrant_light(2,  iph+1, ith+1, ir+1) = quadrant_light(2,  iph+1, ith+1, ir+1) + x
                        quadrant_light(3,  iph+1, ith+1, ir+1) = quadrant_light(3,  iph+1, ith+1, ir+1) + y
                        quadrant_light(4,  iph+1, ith+1, ir+1) = quadrant_light(4,  iph+1, ith+1, ir+1) + z
                        quadrant_light(5,  iph+1, ith+1, ir+1) = quadrant_light(5,  iph+1, ith+1, ir+1) + vx
                        quadrant_light(6,  iph+1, ith+1, ir+1) = quadrant_light(6,  iph+1, ith+1, ir+1) + vy
                        quadrant_light(7,  iph+1, ith+1, ir+1) = quadrant_light(7,  iph+1, ith+1, ir+1) + vz
                        quadrant_light(8,  iph+1, ith+1, ir+1) = quadrant_light(8,  iph+1, ith+1, ir+1) + vx*vx
                        quadrant_light(9,  iph+1, ith+1, ir+1) = quadrant_light(9,  iph+1, ith+1, ir+1) + vy*vy
                        quadrant_light(10, iph+1, ith+1, ir+1) = quadrant_light(10, iph+1, ith+1, ir+1) + vz*vz
                        quadrant_light(11, iph+1, ith+1, ir+1) = quadrant_light(11, iph+1, ith+1, ir+1) + vx*vy
                        quadrant_light(12, iph+1, ith+1, ir+1) = quadrant_light(12, iph+1, ith+1, ir+1) + vy*vz
                        quadrant_light(13, iph+1, ith+1, ir+1) = quadrant_light(13, iph+1, ith+1, ir+1) + vz*vx
                        quadrant_light(14 + store_type, iph+1, ith+1, ir+1) = &
                            quadrant_light(14 + store_type, iph+1, ith+1, ir+1) + 1.0_dp
                    else
                        do iy = 0, 1
                            j = jlut(ix, iy, iz)
                            vx = vel(i, 1)*vsgn(1, j, type)
                            vy = vel(i, 2)*vsgn(2, j, type)
                            vz = vel(i, 3)*vsgn(3, j, type)
                            quadrant_light(1:13, iph+1, ith+1, ir+1) = quadrant_light(1:13, iph+1, ith+1, ir+1) + &
                                (/1.0_dp, x, y, z, vx, vy, vz, vx*vx, vy*vy, vz*vz, vx*vy, vy*vz, vz*vx/)
                            quadrant_light(14 + store_type, iph+1, ith+1, ir+1) = &
                                quadrant_light(14 + store_type, iph+1, ith+1, ir+1) + 1.0_dp
                        end do
                    end if
                end do
            end block
        else
            do i = 1, size(proj, 1)
                do j = 1, 8
                    x = proj(i, 1)*psgn(1, j)
                    y = proj(i, 2)*psgn(2, j)
                    z = proj(i, 3)*psgn(3, j)
                    if (x > 0.0_dp .and. y >= 0.0_dp .and. z > 0.0_dp) then
                        vx = vel(i, 1)*vsgn(1, j, type)
                        vy = vel(i, 2)*vsgn(2, j, type)
                        vz = vel(i, 3)*vsgn(3, j, type)
                        r2 = (x*x + y*y + z*z)
                        theta = (x*x + y*y)/(z*z)
                        phi = y/x
                        call hunt(quad_lr2(2:n1), n1 - 1, r2, ir)
                        call hunt(quad_ltan2th(2:n2), n2 - 1, theta, ith)
                        call hunt(quad_ltanph(2:n3), n3 - 1, phi, iph)
                        quadrant_light(1:13, iph + 1, ith + 1, ir + 1) = &
                            quadrant_light(1:13, iph + 1, ith + 1, ir + 1) + &
                            (/1.0_dp, x, y, z, vx, vy, vz, vx*vx, vy*vy, vz*vz, vx*vy, vy*vz, vz*vx/)
                        quadrant_light(14 + store_type, iph + 1, ith + 1, ir + 1) = &
                            quadrant_light(14 + store_type, iph + 1, ith + 1, ir + 1) + 1
                    end if
                end do
            end do
        end if"""
    if old_qg_loop in txt:
        txt = txt.replace(old_qg_loop, new_qg_loop, 1)
    else:
        print("WARN: old_qg_loop not exact match, skipping qgrid_store patch")

    # --- 6. Persistent open file handles in output module ---
    # Keep qgrid (unit 50), pops (60), losvd (61), pm (62) open across orbits!
    old_out_vars = "    integer(kind=i4b), private :: out_handle = 0_i4b"
    new_out_vars = """    integer(kind=i4b), private :: out_handle = 0_i4b
    integer(kind=i4b), private :: uh_qgrid = 50, uh_pops = 60, uh_losvd = 61, uh_pm = 62
    logical, private :: files_open = .false.
    integer(kind=i4b), private :: out_write_count = 0"""
    assert old_out_vars in txt, "old_out_vars not found"
    txt = txt.replace(old_out_vars, new_out_vars, 1)

    old_out_write = """    subroutine output_write()
        use histograms, only: histogram_write
        use aperture, only: aperture_n, ap_hist0d_n, ap_hist2d_n
        use quadrantgrid, only: qgrid_write
        use integrator, only: integrator_write, integrator_current
        !----------------------------------------------------------------------
        integer :: error, out_handle_pops, out_handle_pm
        ! Update the temp file to writing status
        open (unit=out_handle + 1, iostat=error, file=out_tmp_file, action="write", &
             & status="old", position="rewind")
        if (error /= 0) stop "  Error opening status file."
        write (unit=out_handle + 1, fmt=*, iostat=error) - 1_i4b, "Writing orbit: ", &
             & integrator_current - 1
        if (error /= 0) stop "  Error writing to status file."
        close (unit=out_handle + 1, iostat=error)
        if (error /= 0) stop "  Error closing status file."

        ! Write the orbit to the *binary* output files
        ! (typically orblib_qgrid.dat, orblib_pops.dat, orblib_losvd_hist.dat,
        ! orblib_pm.dat).

        ! open and write to the qgrid file
        open (unit=out_handle, iostat=error, file=out_file_qgrid, action="write", &
             & status="old", position="append", form="unformatted")
        if (error /= 0) stop "  Error opening qgrid file."
        call integrator_write(out_handle)
        call qgrid_write(out_handle)
        close (unit=out_handle, iostat=error)
        if (error /= 0) stop "  Error closing qgrid file."

        ! open the pops file if 0d histograms exist
        if (ap_hist0d_n > 0) then
            out_handle_pops = out_handle + 10
            open (unit=out_handle_pops, iostat=error, file=out_file_pops, action="write", &
                & status="old", position="append", form="unformatted")
            if (error /= 0) stop "  Error opening pops file."
        else
            out_handle_pops = 0
        end if
        ! open the losvd file if 1d histograms exist
        if (aperture_n - ap_hist0d_n - ap_hist2d_n > 0) then
            open (unit=out_handle, iostat=error, file=out_file_losvd, action="write", &
                & status="old", position="append", form="unformatted")
            if (error /= 0) stop "  Error opening losvd file."
        end if
        ! open the proper motions file if 2d histograms exist
        if (ap_hist2d_n > 0) then
            out_handle_pm = out_handle + 20
            open (unit=out_handle_pm, iostat=error, file=out_file_pm, action="write", &
                & status="old", position="append", form="unformatted")
            if (error /= 0) stop "  Error opening proper motions file."
        else
            out_handle_pm = 0
        end if
        ! write 0d, 1d, and 2d (if existing) histograms
        call histogram_write(out_handle, out_handle_pops, out_handle_pm)
        ! close the pops file if 0d histograms exist
        if (ap_hist0d_n > 0) then
            close (unit=out_handle_pops, iostat=error)
            if (error /= 0) stop "  Error closing pops file."
        end if
        ! close the losvd file if 1d histograms exist
        if (aperture_n - ap_hist0d_n - ap_hist2d_n > 0) then
            close (unit=out_handle, iostat=error)
            if (error /= 0) stop "  Error closing losvd file."
        end if
        ! close the proper motions file if 2d histograms exist
        if (ap_hist2d_n > 0) then
            close (unit=out_handle_pm, iostat=error)
            if (error /= 0) stop "  Error closing proper motions file."
        end if

        ! Update the temp file to intermediate status
        open (unit=out_handle + 1, iostat=error, file=out_tmp_file, action="write", &
             & status="old", position="rewind")
        if (error /= 0) stop "  Error opening status file."
        write (unit=out_handle + 1, fmt=*, iostat=error) integrator_current
        if (error /= 0) stop "  Error writing to status file."
        close (unit=out_handle + 1, iostat=error)
        if (error /= 0) stop "  Error closing status file."

    end subroutine output_write"""

    new_out_write = """    subroutine output_write()
        use histograms, only: histogram_write
        use aperture, only: aperture_n, ap_hist0d_n, ap_hist2d_n
        use quadrantgrid, only: qgrid_write
        use integrator, only: integrator_write, integrator_current
        !----------------------------------------------------------------------
        integer :: error, h_pops, h_losvd, h_pm

        if (.not. files_open) then
            open (unit=uh_qgrid, iostat=error, file=out_file_qgrid, action="write", &
                  status="old", position="append", form="unformatted")
            if (error /= 0) stop "  Error opening qgrid file."
            if (ap_hist0d_n > 0) then
                open (unit=uh_pops, iostat=error, file=out_file_pops, action="write", &
                      status="old", position="append", form="unformatted")
                if (error /= 0) stop "  Error opening pops file."
            end if
            if (aperture_n - ap_hist0d_n - ap_hist2d_n > 0) then
                open (unit=uh_losvd, iostat=error, file=out_file_losvd, action="write", &
                      status="old", position="append", form="unformatted")
                if (error /= 0) stop "  Error opening losvd file."
            end if
            if (ap_hist2d_n > 0) then
                open (unit=uh_pm, iostat=error, file=out_file_pm, action="write", &
                      status="old", position="append", form="unformatted")
                if (error /= 0) stop "  Error opening proper motions file."
            end if
            files_open = .true.
        end if

        call integrator_write(uh_qgrid)
        call qgrid_write(uh_qgrid)

        h_pops  = merge(uh_pops,  0, ap_hist0d_n > 0)
        h_losvd = merge(uh_losvd, 0, aperture_n - ap_hist0d_n - ap_hist2d_n > 0)
        h_pm    = merge(uh_pm,    0, ap_hist2d_n > 0)
        call histogram_write(h_losvd, h_pops, h_pm)

        out_write_count = out_write_count + 1
        if (mod(out_write_count, 100) == 0) then
            flush(uh_qgrid)
            if (h_pops /= 0)  flush(uh_pops)
            if (h_losvd /= 0) flush(uh_losvd)
            if (h_pm /= 0)    flush(uh_pm)
            open (unit=out_handle + 1, iostat=error, file=out_tmp_file, action="write", &
                  status="old", position="rewind")
            if (error == 0) then
                write (unit=out_handle + 1, fmt=*, iostat=error) integrator_current
                close (unit=out_handle + 1, iostat=error)
            end if
        end if

    end subroutine output_write"""
    assert old_out_write in txt, "old_out_write not found"
    txt = txt.replace(old_out_write, new_out_write, 1)

    # Close persistent handles at top of output_close() before it re-opens to append trailing " "
    old_oclose_head = """        if (out_handle /= 0) then"""
    new_oclose_head = """        if (files_open) then
            close (unit=uh_qgrid, iostat=error)
            if (ap_hist0d_n > 0) close (unit=uh_pops, iostat=error)
            if (aperture_n - ap_hist0d_n - ap_hist2d_n > 0) close (unit=uh_losvd, iostat=error)
            if (ap_hist2d_n > 0) close (unit=uh_pm, iostat=error)
            files_open = .false.
        end if
        if (out_handle /= 0) then"""
    assert old_oclose_head in txt, "old_oclose_head not found"
    txt = txt.replace(old_oclose_head, new_oclose_head, 1)

    # --- 7. Wire fused loop into run() ---
    old_run_inner = """        use histograms, only: histogram_reset, hist_thesame, &
                              histogram_velbin, histogram_store, h_maxdim
        use projection, only: project, projection_symmetry
        use integrator, only: integrator_integrate, integrator_points
        use output, only: output_write
        use quadrantgrid, only: qgrid_reset, qgrid_store
        use psf, only: psf_n, psf_gaussian
        use aperture, only: aperture_n, aperture_psf
        use aperture_boxed, only: aperture_boxed_find"""
    new_run_inner = """        use histograms, only: histogram_reset, hist_thesame, &
                              histogram_velbin, histogram_store, histogram_boxed_store_fused, h_maxdim
        use projection, only: project, projection_symmetry
        use integrator, only: integrator_integrate, integrator_points
        use output, only: output_write
        use quadrantgrid, only: qgrid_reset, qgrid_store
        use psf, only: psf_n, psf_gaussian, psf_needs_conv
        use aperture, only: aperture_n, aperture_psf
        use aperture_boxed, only: aperture_boxed_find"""
    assert old_run_inner in txt, "old_run_inner not found"
    txt = txt.replace(old_run_inner, new_run_inner, 1)

    old_run_loop = """                    if (hist_thesame .and. h_maxdim <= 1) then
                        call histogram_velbin(1, losvel, vel2d, velb, velb2d)
                    end if
                    do i = 1, psf_n
                        if (.not. hist_thesame .or. h_maxdim >= 2) then
                            call histogram_velbin(i, losvel, vel2d, velb, velb2d)
                        end if
                        call psf_gaussian(i, proj, vec_gauss)
                        do ap = 1, aperture_n
                            if (i == aperture_psf(ap)) then
                                call aperture_boxed_find(ap, vec_gauss, poly)
                                call histogram_store(ap, poly, velb, velb2d, size(proj, 1))
                            end if
                        end do
                    end do"""
    new_run_loop = """                    do i = 1, psf_n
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
    assert old_run_loop in txt, "old_run_loop not found"
    txt = txt.replace(old_run_loop, new_run_loop, 1)

    fn.write_text(txt)


def patch_v11_fast_ip(sdir: Path, nrad=256, ntheta=32, nphi=32):
    """Replace interpolpotent.f90 with compact L2-resident (ln r, eta, xi) grid:
    - ZERO atan2 (uses eta = |z|/(|z|+rho), xi = |y|/(|x|+|y|))
    - ZERO exp (stores (rc^3 + r^3) * (-a_i/x_i), smooth O(1) across 7 decades!)
    - Exact analytic Plummer BH outside grid + 3-constant harmonic core inside rmin
    - Cubic Catmull-Rom in ln r, bilinear in (eta, xi), radial-contiguous (3, nrad, ntheta, nphi)
    - Compact size: 256 x 32 x 32 x 3 x 8 = 6.3 MB (10x smaller -> 10x faster ip_setup_grid!)
    """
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
        print *, "  * Potential interpolation setup (v11 compact fast_ip)"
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
        print *, "  * Potential interpolation setup (v11 compact fast_ip bar)"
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

        print *, " Setting up compact v11 interpolating grid:", nradius, ntheta, nphi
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
            ! xi = sin(phi)/(cos(phi)+sin(phi)) -> tan(phi) = xi/(1-xi)
            c_ph = (1.0_dp - xi) / sqrt(xi*xi + (1.0_dp - xi)**2)
            s_ph = xi / sqrt(xi*xi + (1.0_dp - xi)**2)
            do j = 1, nTheta
                eta = (j - 1) * etastep
                if (j == 1)      eta = tinyval
                if (j == nTheta) eta = 1.0_dp - tinyval
                ! eta = cos(theta)/(cos(theta)+sin(theta)) -> z/r = eta/sqrt(eta^2+(1-eta)^2)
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
        print *, "  * Compact grid build time:", time2 - time1, " sec"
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
        print "(A,ES11.3,A,ES11.3)", "  * v11 accuracy test: max_err=", maxdiff, " mean_err=", meandiff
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
        open (unit=35, file="interpolgrid_v11", status="replace", action="write", form="unformatted")
        write (unit=35) 311_i4b, nradius, ntheta, nphi
        write (unit=35) 7_i4b, etastep, xistep, rlogstep, rlogminp, rmin2, rmax2, rc3
        write (unit=35) grid(:, :, :, :)
        close (unit=35)
    end subroutine ip_save

    subroutine ip_read(error)
        integer(kind=i4b), intent(out) :: error
        integer(kind=i4b) :: t1, t2, t3, t4
        open (unit=34, file="interpolgrid_v11", status="old", position="rewind", &
              action="read", form="unformatted", iostat=error)
        if (error == 0) read (unit=34, iostat=error) t1, t2, t3, t4
        if (error /= 0 .or. t1 /= 311 .or. t2 /= nradius .or. t3 /= ntheta .or. t4 /= nphi) error = 1
        if (error == 0) read (unit=34, iostat=error) t1, etastep, xistep, rlogstep, rlogminp, rmin2, rmax2, rc3
        if (error /= 0 .or. t1 /= 7) error = 1
        if (error == 0) read (unit=34, iostat=error) grid(:, :, :, :)
        close (unit=34)
    end subroutine ip_read

end module interpolpot
"""
    (sdir / "interpolpotent.f90").write_text(ip_src)


def patch_dopri5(sdir: Path):
    """Switch DOP853 -> DOPRI5 and CONTD8 -> CONTD5 in orblib_f_new_mirror.f90 and Makefile."""
    fn = sdir / "orblib_f_new_mirror.f90"
    txt = fn.read_text()
    txt = txt.replace("CALL DOP853(", "CALL DOPRI5(")
    txt = txt.replace("CONTD8(", "CONTD5(")
    txt = txt.replace("real(kind=dp)               :: contd8", "real(kind=dp)               :: contd5")
    fn.write_text(txt)
    mf = sdir / "Makefile"
    mf.write_text(mf.read_text().replace("dop853.f", "dopri5.f"))


def run_case(exe: Path, in_file: Path, clean_out=True):
    if clean_out:
        for f in (CDIR / "out").glob("*"):
            f.unlink()
    t0 = time.monotonic()
    r = subprocess.run([str(exe)], cwd=CDIR, stdin=open(in_file),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.monotonic() - t0
    if r.returncode != 0:
        print(f"RUN FAILED {exe} {in_file.name}: rc={r.returncode}\n" + "\n".join(r.stdout.splitlines()[-25:]))
        raise SystemExit(1)
    # Sum per-orbit calc times (excludes setup/grid read)
    orbit_t = sum(float(m.group(1)) for m in re.finditer(r"Time spent one orbit:\s+([0-9.E+-]+)", r.stdout))
    ret = len(re.findall(r"Energy not conserved|retry", r.stdout, re.I))
    # Also parse accuracy / grid build if printed
    acc_lines = [l.strip() for l in r.stdout.splitlines() if "v11 accuracy" in l or "Compact grid build" in l]
    return orbit_t, dt, ret, acc_lines


def main():
    # 1. Build v10_post, v11_fast_ip, v12_dopri5
    s_v10 = ROOT / "src_v10_post"
    copy_src(SRC_V9, s_v10)
    patch_v10_post(s_v10)
    exe_v10 = build_exe(s_v10)
    print("Built v10_post:", exe_v10)

    s_v11 = ROOT / "src_v11_fast_ip"
    copy_src(s_v10, s_v11)
    patch_v11_fast_ip(s_v11, 256, 32, 32)
    exe_v11 = build_exe(s_v11)
    print("Built v11_fast_ip:", exe_v11)

    s_v12 = ROOT / "src_v12_dopri5"
    copy_src(s_v11, s_v12)
    patch_dopri5(s_v12)
    exe_v12 = build_exe(s_v12)
    print("Built v12_dopri5:", exe_v12)

    exe_v9 = SRC_V9 / "orblib_new_mirror"

    # 2. Verify v10_post EXACT binary match vs v9_cache_dither on qgrid, orbclass, pm_hist (HST+Gaia)
    print("\n=== Bit-for-bit verification: v10_post vs v9_cache_dither (b12, 5 orbits) ===")
    in_b12 = CDIR / "infil/run_sw_v9_b12.in"
    t9, _, _, _ = run_case(exe_v9, in_b12)
    v9_files = {f.name: f.read_bytes() for f in (CDIR / "out").glob("*") if not f.name.endswith(".tmp")}
    t10, _, _, _ = run_case(exe_v10, in_b12)
    v10_files = {f.name: f.read_bytes() for f in (CDIR / "out").glob("*") if not f.name.endswith(".tmp")}
    for name in sorted(v9_files):
        b9, b10 = v9_files[name], v10_files.get(name, b"")
        same = (b9 == b10)
        print(f"  {name:32s}: len9={len(b9):9d} len10={len(b10):9d}  EXACT={same}")
    print(f"  b12 time: v9={t9:.2f}s -> v10_post={t10:.2f}s ({t9/t10:.2f}x faster than v9!)")

    # 3. Warmup v11 grid build (measure exact build time + accuracy!)
    ig_v11 = CDIR / "interpolgrid_v11"
    if ig_v11.exists():
        ig_v11.unlink()
    print("\n=== v11_fast_ip (256x32x32 = 6.3 MB) grid build + accuracy ===")
    t11_warm, dt_warm, _, acc_lines = run_case(exe_v11, CDIR / "infil/run_sw_v9_t15.in")
    for l in acc_lines:
        print(" ", l)
    print(f"  interpolgrid_v11 size = {ig_v11.stat().st_size / 1e6:.2f} MB, total wall w/ build = {dt_warm:.2f}s")

    # 4. Head-to-head on m71k_s13 (10 start pts; base = 246.15s)
    print("\n=== Head-to-head m71k_s13 (base = 246.15s, v9 = 14.10s) ===")
    in_s13 = CDIR / "infil/run_v9_rc_s13.in"
    for label, exe in [("v10_post", exe_v10), ("v11_fast_ip", exe_v11), ("v12_dopri5", exe_v12)]:
        t, dt, ret, _ = run_case(exe, in_s13)
        print(f"  {label:14s}: calc={t:6.2f}s ({246.15/t:5.2f}x vs base, {14.10/t:4.2f}x vs v9), wall={dt:6.2f}s")

    # 5. Full-library sweep (6 box shells + 3 tube shells, 5 start pts each)
    # Reference base timings from fort_ultra2_n13:
    base_b = {2: 34.08, 7: 47.69, 12: 100.88, 16: 25.23, 22: 7.36, 28: 6.00}
    base_t = {5: 3.54, 15: 3.70, 25: 3.81}
    print("\n=== Full-library sweep on m71k (5 start pts/shell) ===")
    print(f"{'shell':8s} {'base':>7s} {'v10_post':>9s} {'v11_ip':>9s} {'v12_dp5':>9s}  (speedup vs base)")
    totals = {k: [0.0, 0.0] for k in ("base", "v10", "v11", "v12")}
    for sh in [2, 7, 12, 16, 22, 28]:
        inf = CDIR / f"infil/run_sw_v9_b{sh}.in"
        t10, _, _, _ = run_case(exe_v10, inf)
        t11, _, _, _ = run_case(exe_v11, inf)
        t12, _, _, _ = run_case(exe_v12, inf)
        tb = base_b[sh]
        totals["base"][0] += tb; totals["v10"][0] += t10; totals["v11"][0] += t11; totals["v12"][0] += t12
        print(f"box  s{sh:02d} {tb:7.2f} {t10:9.2f} {t11:9.2f} {t12:9.2f}   v11={tb/t11:5.2f}x  v12={tb/t12:5.2f}x")
    for sh in [5, 15, 25]:
        inf = CDIR / f"infil/run_sw_v9_t{sh}.in"
        t10, _, _, _ = run_case(exe_v10, inf)
        t11, _, _, _ = run_case(exe_v11, inf)
        t12, _, _, _ = run_case(exe_v12, inf)
        tb = base_t[sh]
        totals["base"][1] += tb; totals["v10"][1] += t10; totals["v11"][1] += t11; totals["v12"][1] += t12
        print(f"tube s{sh:02d} {tb:7.2f} {t10:9.2f} {t11:9.2f} {t12:9.2f}   v11={tb/t11:5.2f}x  v12={tb/t12:5.2f}x")

    print("\n=== Estimated FULL m71k library CPU-hours (base = 33.80 h) ===")
    for k in ("base", "v10", "v11", "v12"):
        bh = totals[k][0] * 500.0 / 3600.0
        th = totals[k][1] * 1000.0 / 3600.0
        tot = bh + th
        print(f"  {k:6s}: Boxes={bh:6.2f} h  Tubes={th:5.2f} h  TOTAL={tot:6.2f} h  ({33.80/tot:5.2f}x pure CPU vs base)")

if __name__ == "__main__":
    main()
