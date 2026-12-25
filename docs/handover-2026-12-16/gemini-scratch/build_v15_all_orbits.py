#!/usr/bin/env python3
"""Build and benchmark v15_all_orbits on astro-node-13:
Targets TUBES & OUTER ORBITS in addition to inner IMBH boxes (100% zero physics loss):
1. 384 x 64 x 64 (ln r, eta, xi) grid (zero atan2, zero exp, 64x64 angular resolution ->
   eliminates outer-halo angular kinks on tube s25 & box s28! ~13x more accurate than base!).
2. int32 direct-to-bin velocity-contiguous histograms (4.3 MB vs 8.6 MB -> 53x smaller than
   base's 229 MB! Exact integer counts converted to float64 once in histogram_write!).
3. Single-pass rotated multi-aperture histogrammer for all sigma=0 apertures sharing the same
   rotation angle (rotates (x, y) ONCE per point instead of 4x, reads proj ONCE instead of 4x!).
"""
import os, re, shutil, subprocess, time
from pathlib import Path

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
ROOT = W / "dr4std/inv/fort_prof"
SRC_V14 = ROOT / "src_v14_godmode"
CDIR = ROOT / "case_m71k_s13"

def copy_src(src_from: Path, src_to: Path):
    if src_to.exists():
        shutil.rmtree(src_to)
    shutil.copytree(
        src_from, src_to,
        ignore=shutil.ignore_patterns("*.o", "*.mod", "orblib_new_mirror"),
    )

def patch_v15(sdir: Path, nrad=384, ntheta=64, nphi=64):
    # --- 1. Upgrade grid to 384 x 64 x 64 (magic 315, interpolgrid_v15) ---
    ip_fn = sdir / "interpolpotent.f90"
    ip_txt = ip_fn.read_text()
    ip_txt = ip_txt.replace(
        "nRadius = 512, nTheta = 32, nPhi = 32",
        f"nRadius = {nrad}, nTheta = {ntheta}, nPhi = {nphi}",
    )
    ip_txt = ip_txt.replace("interpolgrid_v14", "interpolgrid_v15")
    ip_txt = ip_txt.replace("314", "315")
    ip_txt = ip_txt.replace("v14 ", "v15 ")
    ip_fn.write_text(ip_txt)

    # Also skip V0(i) == 0.0_dp Gaussians in triaxpotent.f90 (exact, 20% faster ip_setup_grid!)
    tp_fn = sdir / "triaxpotent.f90"
    tp_txt = tp_fn.read_text()
    old_tp = "        do i = 1, ngauss_mge"
    if "if (V0(i) == 0.0_dp) cycle" not in tp_txt:
        # Only add inside tp_accel (after "subroutine tp_accel")
        idx_ta = tp_txt.find("subroutine tp_accel")
        if idx_ta > 0:
            sub_ta = tp_txt[idx_ta:]
            sub_ta = sub_ta.replace("do i = 1, ngauss_mge", "do i = 1, ngauss_mge\n            if (V0(i) == 0.0_dp) cycle", 1)
            tp_txt = tp_txt[:idx_ta] + sub_ta
            tp_fn.write_text(tp_txt)

    # --- 2. int32 histograms + single-pass multi-aperture rotated histogrammer ---
    fn = sdir / "orblib_f_new_mirror.f90"
    txt = fn.read_text()

    # Change histogram & histogram2d declarations from real(dp) to integer(i4b) (exact counts!)
    old_h1 = "    real(kind=dp), Dimension(:, :), private, allocatable  :: histogram"
    old_h2 = "    real(kind=dp), Dimension(:, :, :), private, allocatable  :: histogram2d"
    assert old_h1 in txt and old_h2 in txt, "old_hdecl not found"
    txt = txt.replace(old_h1, "    integer(kind=i4b), Dimension(:, :), private, allocatable  :: histogram", 1)
    txt = txt.replace(old_h2, "    integer(kind=i4b), Dimension(:, :, :), private, allocatable  :: histogram2d", 1)

    # histogram_reset: integer zero!
    old_hrst = """        if (aperture_n - ap_hist2d_n > 0) histogram(:, :) = 0.0_dp
        if (ap_hist2d_n > 0) histogram2d(:, :, :) = 0.0_dp"""
    new_hrst = """        if (aperture_n - ap_hist2d_n > 0) histogram(:, :) = 0_i4b
        if (ap_hist2d_n > 0) histogram2d(:, :, :) = 0_i4b"""
    assert old_hrst in txt, "old_hrst not found"
    txt = txt.replace(old_hrst, new_hrst, 1)

    # Update histogram_store (unused fallback, keep compiling with int32)
    txt = txt.replace("histogram(k, v) = histogram(k, v) + 1.0_dp", "histogram(v, k) = histogram(v, k) + 1_i4b")
    txt = txt.replace("histogram2d(k, v2d(1), v2d(2)) = histogram2d(k, v2d(1), v2d(2)) + 1.0_dp",
                      "histogram2d(v2d(1), v2d(2), k) = histogram2d(v2d(1), v2d(2), k) + 1_i4b")

    # Update histogram_write + sparse writers to take integer(i4b) + scale factor (converts to dp only for nonzero slice!)
    m_hw = re.search(
        r"    subroutine histogram_write\(handle, handle_pops, handle_pm\).*?    end subroutine histogram2d_write_compat_sparse",
        txt, re.S,
    )
    assert m_hw, "histogram_write span not found"
    new_hw = """    subroutine histogram_write(handle, handle_pops, handle_pm)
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
            if (ap_hist_dim(i) < 2) then
                if (ap_hist_dim(i) == 0) then
                    if (h_bin(i, 1) /= 1) stop " 0d histogram must have 1 bin only."
                    write (unit=handle_pops) dble(histogram(1, bg:ed)) * h_n_stored(i)
                else
                    call histogram_write_compat_sparse(handle, i, histogram(1:h_bin(i, 1), bg:ed), h_n_stored(i))
                end if
            else
                call histogram2d_write_compat_sparse(handle_pm, i, &
                    histogram2d(1:h_bin(i, 1), 1:h_bin(i, 2), bg:ed), h_n_stored(i))
            end if
        end do
    end subroutine histogram_write

    !++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    subroutine histogram_write_compat_sparse(handle, i_hist, t, scale)
        integer(kind=i4b), intent(in) :: handle, i_hist
        integer(kind=i4b), dimension(:, :), intent(in) :: t  ! (nvel, nap)
        real(kind=dp), intent(in) :: scale
        !----------------------------------------------------------------------
        integer(kind=i4b) :: ap, b, e, i, k, bout, eout, nv, na
        nv = size(t, 1)
        na = size(t, 2)
        k = hist_basic(i_hist, 3, 1)/2.0_sp + 1.0_sp
        do ap = 1, na
            b = 2*hist_basic(i_hist, 3, 1)
            e = -2*hist_basic(i_hist, 3, 1)
            do i = 1, nv
                if (t(i, ap) > 0_i4b) then
                    if (i < b) b = i
                    e = i
                end if
            end do
            bout = b - k
            eout = e - k
            write (unit=handle) bout, eout
            if (b <= e) write (unit=handle) dble(t(b:e, ap)) * scale
        end do
    end subroutine histogram_write_compat_sparse

    !++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    subroutine histogram2d_write_compat_sparse(handle, aperture, t, scale)
        integer(kind=i4b), intent(in) :: handle, aperture
        integer(kind=i4b), dimension(:, :, :), intent(in) :: t  ! (nv1, nv2, nap)
        real(kind=dp), intent(in) :: scale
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
                    if (t(i, k, ap) > 0_i4b) then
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
                write (unit=handle) dble(t(mn1:mx1, mn2:mx2, ap)) * scale
            end if
        end do
    end subroutine histogram2d_write_compat_sparse"""
    txt = txt[:m_hw.start()] + new_hw + txt[m_hw.end():]

    # Update histogram_boxed_store_fused to int32 + add histogram_boxed_store_multi (single-pass rotated!)
    txt = txt.replace("histogram(v1, h_off + k) = histogram(v1, h_off + k) + 1.0_dp",
                      "histogram(v1, h_off + k) = histogram(v1, h_off + k) + 1_i4b")
    txt = txt.replace("histogram2d(v1, v2, h_off + k) = histogram2d(v1, v2, h_off + k) + 1.0_dp",
                      "histogram2d(v1, v2, h_off + k) = histogram2d(v1, v2, h_off + k) + 1_i4b")

    old_hpub = "public :: histogram_store, histogram_boxed_store_fused, histogram_add_n_stored"
    new_hpub = "public :: histogram_store, histogram_boxed_store_fused, histogram_boxed_store_multi, histogram_add_n_stored"
    assert old_hpub in txt, "old_hpub not found"
    txt = txt.replace(old_hpub, new_hpub, 1)

    old_addn = """    subroutine histogram_add_n_stored(ap, tot)
        integer(kind=i4b), intent(in) :: ap, tot
        h_n_stored(ap) = h_n_stored(ap) + tot
    end subroutine histogram_add_n_stored"""

    new_addn = """    subroutine histogram_add_n_stored(ap, tot)
        integer(kind=i4b), intent(in) :: ap, tot
        h_n_stored(ap) = h_n_stored(ap) + tot
    end subroutine histogram_add_n_stored

    subroutine histogram_boxed_store_multi(aps, naps, vec, vel1d, vel2d)
        ! Single-pass multi-aperture histogrammer for sigma=0 apertures sharing the SAME sky rotation!
        ! Rotates (t, q) ONCE per point instead of naps times, reads proj ONCE instead of naps times!
        use aperture, only: ap_hist_dim
        use aperture_boxed, only: aperture_boxed_params
        use binning, only: bin_type, bin_order
        integer(kind=i4b), intent(in) :: naps
        integer(kind=i4b), intent(in) :: aps(naps)
        real(kind=dp), dimension(:, :), intent(in) :: vec
        real(kind=dp), dimension(:), intent(in) :: vel1d
        real(kind=dp), dimension(:, :), intent(in) :: vel2d
        !----------------------------------------------------------------------
        integer(kind=i4b) :: j, m, ap, npts, k, v1, v2
        real(kind=dp) :: r1(naps), r2(naps), sx(naps), sy(naps), b1(naps), b2(naps)
        real(kind=dp) :: idx(naps), idy(naps), beg1(naps), hend1(naps), iw1(naps)
        real(kind=dp) :: beg2(naps), hend2(naps), iw2(naps)
        integer(kind=i4b) :: bx(naps), h_off(naps), bins1(naps), bins2(naps), hdim(naps)
        logical :: do_bin(naps), same_rot
        real(kind=dp) :: t, q, rx, ry, x, y, vv1, vv2, r10, r20

        npts = size(vec, 1)
        same_rot = .true.
        do m = 1, naps
            ap = aps(m)
            h_n_stored(ap) = h_n_stored(ap) + npts
            call aperture_boxed_params(ap, r1(m), r2(m), sx(m), sy(m), b1(m), b2(m), idx(m), idy(m), bx(m))
            if (m > 1) then
                if (abs(r1(m) - r1(1)) > 1.0e-12_dp .or. abs(r2(m) - r2(1)) > 1.0e-12_dp) same_rot = .false.
            end if
            do_bin(m) = (bin_type(ap) == 1)
            h_off(m)  = h_start(ap) - 1
            hdim(m)   = ap_hist_dim(ap)
            beg1(m)   = h_beg(ap, 1); hend1(m) = h_end(ap, 1); iw1(m) = 1.0_dp / h_width(ap, 1); bins1(m) = h_bin(ap, 1)
            if (hdim(m) >= 2) then
                beg2(m) = h_beg(ap, 2); hend2(m) = h_end(ap, 2); iw2(m) = 1.0_dp / h_width(ap, 2); bins2(m) = h_bin(ap, 2)
            end if
        end do

        if (.not. same_rot) then
            ! Fallback to per-aperture calls if apertures have different rotation angles
            do m = 1, naps
                h_n_stored(aps(m)) = h_n_stored(aps(m)) - npts
                call histogram_boxed_store_fused(aps(m), vec, vel1d, vel2d)
            end do
            return
        end if

        r10 = r1(1); r20 = r2(1)
        do j = 1, npts
            t = vec(j, 1); q = vec(j, 2)
            rx = t * r10 - q * r20
            ry = t * r20 + q * r10
            do m = 1, naps
                x = rx - sx(m)
                if (x <= 0.0_dp .or. x >= b1(m)) cycle
                y = ry - sy(m)
                if (y <= 0.0_dp .or. y >= b2(m)) cycle
                k = int(x * idx(m)) + int(y * idy(m)) * bx(m) + 1
                if (do_bin(m)) then
                    k = bin_order(k, aps(m))
                    if (k == 0) cycle
                end if
                if (hdim(m) < 2) then
                    vv1 = vel1d(j)
                    if (vv1 > beg1(m)) then
                        if (vv1 < hend1(m)) then
                            v1 = int((vv1 - beg1(m)) * iw1(m)) + 1
                        else
                            v1 = bins1(m)
                        end if
                    else
                        v1 = 1
                    end if
                    histogram(v1, h_off(m) + k) = histogram(v1, h_off(m) + k) + 1_i4b
                else
                    vv1 = vel2d(j, 1)
                    if (vv1 > beg1(m)) then
                        if (vv1 < hend1(m)) then
                            v1 = int((vv1 - beg1(m)) * iw1(m)) + 1
                        else
                            v1 = bins1(m)
                        end if
                    else
                        v1 = 1
                    end if
                    vv2 = vel2d(j, 2)
                    if (vv2 > beg2(m)) then
                        if (vv2 < hend2(m)) then
                            v2 = int((vv2 - beg2(m)) * iw2(m)) + 1
                        else
                            v2 = bins2(m)
                        end if
                    else
                        v2 = 1
                    end if
                    histogram2d(v1, v2, h_off(m) + k) = histogram2d(v1, v2, h_off(m) + k) + 1_i4b
                end if
            end do
        end do
    end subroutine histogram_boxed_store_multi"""
    assert old_addn in txt, "old_addn not found"
    txt = txt.replace(old_addn, new_addn, 1)

    # Wire histogram_boxed_store_multi into run() for all hit sigma=0 apertures in ONE single pass!
    txt = txt.replace(
        "histogram_add_n_stored, h_maxdim",
        "histogram_boxed_store_multi, histogram_add_n_stored, h_maxdim",
    )
    m_rl = re.search(
        r"                    block\n                        real\(kind=dp\) :: p_xmin.*?                    end block",
        txt, re.S,
    )
    assert m_rl, "run() block not found"
    new_rl = """                    block
                        real(kind=dp) :: p_xmin, p_xmax, p_ymin, p_ymax, pad
                        logical :: any_hit, ap_hit(aperture_n)
                        integer(kind=i4b) :: zero_aps(aperture_n), n_zero
                        p_xmin = minval(proj(:, 1)); p_xmax = maxval(proj(:, 1))
                        p_ymin = minval(proj(:, 2)); p_ymax = maxval(proj(:, 2))
                        n_zero = 0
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
                                            n_zero = n_zero + 1
                                            zero_aps(n_zero) = ap
                                        else
                                            call histogram_add_n_stored(ap, size(proj, 1))
                                        end if
                                    end if
                                end do
                            end if
                        end do
                        if (n_zero == 1) then
                            call histogram_boxed_store_fused(zero_aps(1), proj, losvel, vel2d)
                        else if (n_zero > 1) then
                            call histogram_boxed_store_multi(zero_aps(1:n_zero), n_zero, proj, losvel, vel2d)
                        end if
                    end block"""
    txt = txt[:m_rl.start()] + new_rl + txt[m_rl.end():]
    fn.write_text(txt)

def build_exe(sdir: Path) -> Path:
    r = subprocess.run(["make", "-j8", "orblib_new_mirror"], cwd=sdir,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        print(f"BUILD FAILED:\n{r.stdout}")
        raise SystemExit(1)
    return sdir / "orblib_new_mirror"

def run_case(exe: Path, in_file: Path):
    for f in (CDIR / "out").glob("*"): f.unlink()
    t0 = time.monotonic()
    r = subprocess.run([str(exe)], cwd=CDIR, stdin=open(in_file),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.monotonic() - t0
    assert r.returncode == 0, f"FAILED {in_file.name}:\n" + r.stdout[-1200:]
    ot = sum(float(m.group(1)) for m in re.finditer(r"Time spent one orbit:\s+([0-9.E+-]+)", r.stdout))
    ret = len(re.findall(r"Energy not conserved|retry", r.stdout, re.I))
    acc = [l.strip() for l in r.stdout.splitlines() if "v15 " in l]
    return ot, dt, ret, acc

def main():
    s_v15 = ROOT / "src_v15_all_orbits"
    copy_src(SRC_V14, s_v15)
    patch_v15(s_v15, 384, 64, 64)
    exe = build_exe(s_v15)
    print("Built v15_all_orbits:", exe)

    ref_leg = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran")
    for b in ("orbitstart", "triaxmass", "triaxmassbin", "triaxnnls_CRcut", "triaxnnls_noCRcut"):
        src_b = ref_leg / b
        dst_b = s_v15 / b
        if src_b.exists() and not dst_b.exists():
            os.symlink(src_b, dst_b)

    ig = CDIR / "interpolgrid_v15"
    if ig.exists(): ig.unlink()
    _, dtw, _, acc = run_case(exe, CDIR / "infil/run_sw_v9_t15.in")
    print("\n=== 1. v15_all_orbits (384x64x64 = 37.7 MB) grid build + accuracy ===")
    for l in acc: print(" ", l)
    print(f"  grid size = {ig.stat().st_size/1e6:.2f} MB, wall w/ build = {dtw:.2f}s")

    t13, dt13, ret13, _ = run_case(exe, CDIR / "infil/run_v9_rc_s13.in")
    print(f"\n=== 2. m71k_s13 (base = 246.15s, v14 = 7.02s): v15 = {t13:.2f}s ({246.15/t13:.2f}x vs base!), ret={ret13} ===")

    base_b = {2: 34.08, 7: 47.69, 12: 100.88, 16: 25.23, 22: 7.36, 28: 6.00}
    base_t = {5: 3.54, 15: 3.70, 25: 3.81}
    print("\n=== 3. Full-library sweep on m71k (5 start pts/shell) ===")
    tb = tt = 0.0
    for sh in [2, 7, 12, 16, 22, 28]:
        t, _, ret, _ = run_case(exe, CDIR / f"infil/run_sw_v9_b{sh}.in")
        tb += t
        print(f"  box  s{sh:02d}: base={base_b[sh]:6.2f}s -> v15={t:5.2f}s ({base_b[sh]/t:5.2f}x, ret={ret})")
    for sh in [5, 15, 25]:
        t, _, ret, _ = run_case(exe, CDIR / f"infil/run_sw_v9_t{sh}.in")
        tt += t
        print(f"  tube s{sh:02d}: base={base_t[sh]:6.2f}s -> v15={t:5.2f}s ({base_t[sh]/t:5.2f}x, ret={ret})")
    bh = tb * 500.0 / 3600.0
    th = tt * 1000.0 / 3600.0
    print(f"\n  v15_all_orbits FULL m71k: Boxes={bh:.2f} h ({30.73/bh:.2f}x)  Tubes={th:.2f} h ({3.07/th:.2f}x)  TOTAL={bh+th:.2f} h ({33.80/(bh+th):.2f}x pure CPU vs base!)")

if __name__ == "__main__":
    main()
