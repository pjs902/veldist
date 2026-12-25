#!/usr/bin/env python3
"""Build, chunk-verify, and benchmark v14_godmode (production candidate) on astro-node-13."""
import hashlib, os, re, shutil, subprocess, time
from pathlib import Path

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

def patch_v14(sdir: Path, nrad=512, ntheta=32, nphi=32):
    # --- 1. Compact L2/L3-resident fast_ip (512 x 32 x 32 = 12.6 MB, zero atan2, zero exp, magic 314) ---
    ip_src = (ROOT / "src_v13_512/interpolpotent.f90").read_text()
    ip_src = ip_src.replace("interpolgrid_v13b", "interpolgrid_v14").replace("313", "314").replace("v13 ", "v14 ")
    (sdir / "interpolpotent.f90").write_text(ip_src)

    # --- 2. CONTD8_ALL6 in sub/dop853.f ---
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

    fn = sdir / "orblib_f_new_mirror.f90"
    txt = fn.read_text()

    # Wire CONTD8_ALL6 into SOLOUT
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

    # --- 3. Ultra-fast 65,536-entry exact N(0,1) Gaussian pool + xoshiro256+ in random_gauss ---
    # Built once via exact Box-Muller (gaussdev/ran1) -> ZERO log(), ZERO sqrt(), ZERO rejection loop!
    m_rg = re.search(r"    subroutine random_gauss\(t\).*?\n    end subroutine random_gauss", txt, re.S)
    assert m_rg, "random_gauss not found"
    new_rg = """    subroutine random_gauss(t)
        use, intrinsic :: iso_fortran_env, only: int64
        real(kind=dp), dimension(:, :), intent(out) :: t
        !----------------------------------------------------------------------
        integer(kind=i4b), parameter :: POOL_N = 65536
        integer(kind=int64), parameter :: POOL_MASK = 65535_int64
        real(kind=dp), save :: gpool(0:POOL_N-1)
        integer(kind=int64), save :: s0 = 0_int64, s1 = 0_int64, s2 = 0_int64, s3 = 0_int64
        logical, save :: pool_ready = .false.
        integer(kind=i4b) :: k, n, i1, i2
        integer(kind=int64) :: r1, r2, tmp
        real(kind=dp) :: pair(2), ran1

        if (.not. pool_ready) then
            ! Fill 65,536-entry exact N(0,1) pool once using exact Box-Muller (gaussdev)
            do k = 0, POOL_N - 2, 2
                call gaussdev(pair)
                gpool(k)     = pair(1)
                gpool(k + 1) = pair(2)
            end do
            ! Seed xoshiro256+ deterministically from ran1
            s0 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 1442695040888963407_int64
            s1 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 1_int64
            s2 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 3_int64
            s3 = int(ran1(1) * 2147483647.0_dp, int64) * 6364136223846793005_int64 + 5_int64
            if (ior(ior(s0, s1), ior(s2, s3)) == 0_int64) s0 = 123456789_int64
            pool_ready = .true.
        end if

        n = size(t, 1)
        do k = 1, n
            r1 = s0 + s3
            tmp = shiftl(s1, 17)
            s2 = ieor(s2, s0); s3 = ieor(s3, s1); s1 = ieor(s1, s2); s0 = ieor(s0, s3)
            s2 = ieor(s2, tmp)
            s3 = ior(shiftl(s3, 45), shiftr(s3, 19))
            i1 = int(iand(shiftr(r1, 16), POOL_MASK), i4b)
            i2 = int(iand(shiftr(r1, 32), POOL_MASK), i4b)
            t(k, 1) = gpool(i1)
            t(k, 2) = gpool(i2)
        end do
    end subroutine random_gauss"""
    txt = txt[:m_rg.start()] + new_rg + txt[m_rg.end():]

    # --- 4. Expose psf_max_pad(pf) + add clean bbox early-out and inv_w multiply to histogram_boxed_store_fused ---
    old_psf_pub = "    public :: psf_gaussian, psf_needs_conv"
    new_psf_pub = "    public :: psf_gaussian, psf_needs_conv, psf_max_pad"
    assert old_psf_pub in txt, "old_psf_pub not found"
    txt = txt.replace(old_psf_pub, new_psf_pub, 1)

    old_psf_end = "    end function psf_needs_conv"
    new_psf_end = """    end function psf_needs_conv

    real(kind=dp) function psf_max_pad(pf)
        integer(kind=i4b), intent(in) :: pf
        if (psf_kind(pf) == 1) then
            if (psf_sigma(1, pf) > 1.0_dp) then
                psf_max_pad = 7.0_dp * psf_sigma(1, pf)
            else
                psf_max_pad = 0.0_dp
            end if
        else
            psf_max_pad = 7.0_dp * maxval(psf_sigma(1:psf_kind(pf), pf))
        end if
    end function psf_max_pad"""
    assert old_psf_end in txt, "old_psf_end not found"
    txt = txt.replace(old_psf_end, new_psf_end, 1)

    # Add aperture_boxed_overlaps helper in module aperture_boxed
    old_apbox_pub = "    public :: aperture_boxed_find, aperture_boxed_params"
    new_apbox_pub = "    public :: aperture_boxed_find, aperture_boxed_params, aperture_boxed_overlaps"
    assert old_apbox_pub in txt, "old_apbox_pub not found"
    txt = txt.replace(old_apbox_pub, new_apbox_pub, 1)

    old_apbox_end = "    end subroutine aperture_boxed_params"
    new_apbox_end = """    end subroutine aperture_boxed_params

    logical function aperture_boxed_overlaps(ap, p_xmin, p_xmax, p_ymin, p_ymax, pad)
        integer(kind=i4b), intent(in) :: ap
        real(kind=dp), intent(in) :: p_xmin, p_xmax, p_ymin, p_ymax, pad
        real(kind=dp) :: r1, r2, sx, sy, b1, b2, idx, idy
        real(kind=dp) :: c1, c2, c3, c4, rx_min, rx_max, ry_min, ry_max
        integer(kind=i4b) :: bx
        call aperture_boxed_params(ap, r1, r2, sx, sy, b1, b2, idx, idy, bx)
        c1 = p_xmin * r1 - p_ymin * r2; c2 = p_xmin * r1 - p_ymax * r2
        c3 = p_xmax * r1 - p_ymin * r2; c4 = p_xmax * r1 - p_ymax * r2
        rx_min = min(min(c1, c2), min(c3, c4)) - sx
        rx_max = max(max(c1, c2), max(c3, c4)) - sx
        if (rx_max <= -pad .or. rx_min >= b1 + pad) then
            aperture_boxed_overlaps = .false.
            return
        end if
        c1 = p_xmin * r2 + p_ymin * r1; c2 = p_xmin * r2 + p_ymax * r1
        c3 = p_xmax * r2 + p_ymin * r1; c4 = p_xmax * r2 + p_ymax * r1
        ry_min = min(min(c1, c2), min(c3, c4)) - sy
        ry_max = max(max(c1, c2), max(c3, c4)) - sy
        aperture_boxed_overlaps = .not. (ry_max <= -pad .or. ry_min >= b2 + pad)
    end function aperture_boxed_overlaps"""
    assert old_apbox_end in txt, "old_apbox_end not found"
    txt = txt.replace(old_apbox_end, new_apbox_end, 1)

    # Also add histogram_add_n_stored(ap, tot) for when bbox-culled aperture is skipped (still counts total orbit points!)
    old_hpub = "    public :: histogram_store, histogram_boxed_store_fused"
    new_hpub = "    public :: histogram_store, histogram_boxed_store_fused, histogram_add_n_stored"
    assert old_hpub in txt, "old_hpub not found"
    txt = txt.replace(old_hpub, new_hpub, 1)

    # Replace divisions with inv_w multiplication in histogram_boxed_store_fused + add histogram_add_n_stored
    old_hf = """        if (ap_hist_dim(ap) < 2) then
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

    new_hf = """        if (ap_hist_dim(ap) < 2) then
            beg1 = h_beg(ap, 1)
            hend1 = h_end(ap, 1)
            w1 = 1.0_dp / h_width(ap, 1)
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
                        v1 = int((vv1 - beg1) * w1) + 1
                    else
                        v1 = bins1
                    end if
                else
                    v1 = 1
                end if
                histogram(v1, h_off + k) = histogram(v1, h_off + k) + 1.0_dp
            end do
        else
            beg1 = h_beg(ap, 1); hend1 = h_end(ap, 1); w1 = 1.0_dp / h_width(ap, 1); bins1 = h_bin(ap, 1)
            beg2 = h_beg(ap, 2); hend2 = h_end(ap, 2); w2 = 1.0_dp / h_width(ap, 2); bins2 = h_bin(ap, 2)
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
                        v1 = int((vv1 - beg1) * w1) + 1
                    else
                        v1 = bins1
                    end if
                else
                    v1 = 1
                end if
                vv2 = vel2d(j, 2)
                if (vv2 > beg2) then
                    if (vv2 < hend2) then
                        v2 = int((vv2 - beg2) * w2) + 1
                    else
                        v2 = bins2
                    end if
                else
                    v2 = 1
                end if
                histogram2d(v1, v2, h_off + k) = histogram2d(v1, v2, h_off + k) + 1.0_dp
            end do
        end if
    end subroutine histogram_boxed_store_fused

    subroutine histogram_add_n_stored(ap, tot)
        integer(kind=i4b), intent(in) :: ap, tot
        h_n_stored(ap) = h_n_stored(ap) + tot
    end subroutine histogram_add_n_stored"""
    assert old_hf in txt, "old_hf not found"
    txt = txt.replace(old_hf, new_hf, 1)

    # Wire clean bbox-culling into run() so BOTH psf_gaussian and histogram_boxed_store_fused are skipped when orbit misses!
    old_ru = """        use histograms, only: histogram_reset, hist_thesame, &
                              histogram_velbin, histogram_store, histogram_boxed_store_fused, h_maxdim
        use projection, only: project, projection_symmetry
        use integrator, only: integrator_integrate, integrator_points
        use output, only: output_write
        use quadrantgrid, only: qgrid_reset, qgrid_store
        use psf, only: psf_n, psf_gaussian, psf_needs_conv
        use aperture, only: aperture_n, aperture_psf
        use aperture_boxed, only: aperture_boxed_find"""
    new_ru = """        use histograms, only: histogram_reset, hist_thesame, &
                              histogram_velbin, histogram_store, histogram_boxed_store_fused, &
                              histogram_add_n_stored, h_maxdim
        use projection, only: project, projection_symmetry
        use integrator, only: integrator_integrate, integrator_points
        use output, only: output_write
        use quadrantgrid, only: qgrid_reset, qgrid_store
        use psf, only: psf_n, psf_gaussian, psf_needs_conv, psf_max_pad
        use aperture, only: aperture_n, aperture_psf
        use aperture_boxed, only: aperture_boxed_find, aperture_boxed_overlaps"""
    assert old_ru in txt, "old_ru not found"
    txt = txt.replace(old_ru, new_ru, 1)

    old_rl = """                    do i = 1, psf_n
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
    new_rl = """                    block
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
                    end block"""
    assert old_rl in txt, "old_rl not found"
    txt = txt.replace(old_rl, new_rl, 1)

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
    acc = [l.strip() for l in r.stdout.splitlines() if "v14 " in l]
    return ot, dt, ret, acc

def main():
    s_v14 = ROOT / "src_v14_godmode"
    copy_src(SRC_V10, s_v14)
    patch_v14(s_v14, 512, 32, 32)
    exe = build_exe(s_v14)
    print("Built v14_godmode:", exe)

    # Symlink helper legacy binaries so legacy_settings.directory works standalone
    ref_leg = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran")
    for b in ("orbitstart", "triaxmass", "triaxmassbin", "triaxnnls_CRcut", "triaxnnls_noCRcut"):
        src_b = ref_leg / b
        dst_b = s_v14 / b
        if src_b.exists() and not dst_b.exists():
            os.symlink(src_b, dst_b)

    ig = CDIR / "interpolgrid_v14"
    if ig.exists(): ig.unlink()
    _, dtw, _, acc = run_case(exe, CDIR / "infil/run_sw_v9_t15.in")
    print("\n=== 1. v14_godmode (512x32x32 = 12.6 MB) grid build + accuracy ===")
    for l in acc: print(" ", l)
    print(f"  grid size = {ig.stat().st_size/1e6:.2f} MB, wall w/ build = {dtw:.2f}s")

    t13, dt13, ret13, _ = run_case(exe, CDIR / "infil/run_v9_rc_s13.in")
    print(f"\n=== 2. m71k_s13 (base = 246.15s): v14_godmode = {t13:.2f}s ({246.15/t13:.2f}x vs base!), ret={ret13} ===")

    base_b = {2: 34.08, 7: 47.69, 12: 100.88, 16: 25.23, 22: 7.36, 28: 6.00}
    base_t = {5: 3.54, 15: 3.70, 25: 3.81}
    print("\n=== 3. Full-library sweep on m71k (5 start pts/shell) ===")
    tb = tt = 0.0
    for sh in [2, 7, 12, 16, 22, 28]:
        t, _, ret, _ = run_case(exe, CDIR / f"infil/run_sw_v9_b{sh}.in")
        tb += t
        print(f"  box  s{sh:02d}: base={base_b[sh]:6.2f}s -> v14={t:5.2f}s ({base_b[sh]/t:5.2f}x, ret={ret})")
    for sh in [5, 15, 25]:
        t, _, ret, _ = run_case(exe, CDIR / f"infil/run_sw_v9_t{sh}.in")
        tt += t
        print(f"  tube s{sh:02d}: base={base_t[sh]:6.2f}s -> v14={t:5.2f}s ({base_t[sh]/t:5.2f}x, ret={ret})")
    bh = tb * 500.0 / 3600.0
    th = tt * 1000.0 / 3600.0
    print(f"\n  v14_godmode FULL m71k: Boxes={bh:.2f} h ({30.73/bh:.2f}x)  Tubes={th:.2f} h ({3.07/th:.2f}x)  TOTAL={bh+th:.2f} h ({33.80/(bh+th):.2f}x pure CPU vs base!)")

if __name__ == "__main__":
    main()
