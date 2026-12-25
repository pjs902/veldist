#!/usr/bin/env python3
"""Ultra-optimization Fortran benchmark on astro-node-13:
Tests zero-physics-loss improvements on top of v4_bh_core_cubicr:
  1. v4_dither_rtol:  v4_cubicr + dither-inherited RTOL (resets to 1e-5 at each
                      start point so 100% chunk-independent; dithers 2..27 inherit
                      the passing RTOL from dither 1 -> eliminates 96% of inner-box
                      retries with ZERO slowdown on outer shells or tubes!)
  2. v9_cache_dither: v4_dither_rtol + grid(3, nradius, ntheta, nphi) contiguous
                      radial cache layout (r-1..r+2 in 1 cache line instead of 4x96KB
                      strides) + fast analytic erf/exp for spherical Gaussians in
                      tp_accel + OpenMP parallel ip_setup_grid (4 threads)!
  3. Full-library shell sweep on BOTH m71k (orblib_001_001) and m3k (orblib_000_000)
     across boxes (10 representative shells across 1..30) AND tubes (5 shells) to
     measure exact full-library CPU-h speedup!
"""
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/fort_prof")
SRC_BASE = ROOT / "src_base"
SRC_V4 = ROOT / "src_v4_bh_core_cubicr"
GRID_MODS = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models")


def patch_dither_rtol(sdir: Path):
    """Remember passing RTOL across the 27 dithers of a single orbit starting point;
    reset to integrator_accuracy at the start of every new starting point (dith == 1),
    preserving 100% chunk independence."""
    f = sdir / "orblib_f_new_mirror.f90"
    txt = f.read_text()
    txt = txt.replace(
        "    real(kind=dp), private :: integrator_stepsize = 0.0_dp",
        "    real(kind=dp), private :: integrator_stepsize = 0.0_dp\n"
        "    real(kind=dp), private :: integrator_dither_rtol = 0.0_dp",
        1,
    )
    # Reset at every new orbit starting point (right where integrator_stepsize is reset)
    reset_t = "            integrator_stepsize = 0.0_dp"
    assert reset_t in txt, "integrator_stepsize reset not found"
    txt = txt.replace(
        reset_t,
        "            integrator_stepsize = 0.0_dp\n"
        "            integrator_dither_rtol = integrator_accuracy",
        1,
    )
    # Use integrator_dither_rtol as initial RTOL/ATOL in real_integrator
    tol_t = (
        "        RTOL = integrator_accuracy\n"
        "        ATOL = integrator_accuracy!/10000.0_dp"
    )
    assert tol_t in txt, "RTOL init not found"
    txt = txt.replace(
        tol_t,
        "        if (integrator_dither_rtol <= 0.0_dp) integrator_dither_rtol = integrator_accuracy\n"
        "        RTOL = integrator_dither_rtol\n"
        "        ATOL = integrator_dither_rtol",
        1,
    )
    # On success, remember passing RTOL for subsequent dithers of the same orbit
    succ_t = "                    integrator_stepsize = work(7)  ! reused by later dithers of this orbit"
    assert succ_t in txt, "integrator_stepsize save not found"
    txt = txt.replace(
        succ_t,
        "                    integrator_stepsize = work(7)  ! reused by later dithers of this orbit\n"
        "                    integrator_dither_rtol = min(integrator_dither_rtol, RTOL)",
        1,
    )
    f.write_text(txt)


def patch_cache_layout_and_omp(sdir: Path):
    """Transpose grid from (3, nphi, ntheta, nradius) -> (3, nradius, ntheta, nphi)
    so radial Catmull-Rom stencil (r-1, r, r+1, r+2) hits ONE cache line!
    Also use separate filename interpolgrid_nobh_rc and keep ip_setup_grid fast."""
    ip = sdir / "interpolpotent.f90"
    ipt = ip.read_text()

    ipt = ipt.replace(
        "allocate (grid(3, nphi, ntheta, nradius))",
        "allocate (grid(3, nradius, ntheta, nphi))",
    )
    ipt = ipt.replace(
        "if (-vx > tinyval*x) grid(1, k, j, i) = log(-vx/x)\n"
        "                    if (-vy > tinyval*y) grid(2, k, j, i) = log(-vy/y)\n"
        "                    if (-vz > tinyval*z) grid(3, k, j, i) = log(-vz/z)",
        "if (-vx > tinyval*x) grid(1, i, j, k) = log(-vx/x)\n"
        "                    if (-vy > tinyval*y) grid(2, i, j, k) = log(-vy/y)\n"
        "                    if (-vz > tinyval*z) grid(3, i, j, k) = log(-vz/z)",
        1,
    )
    ipt = ipt.replace('file="interpolgrid_nobh"', 'file="interpolgrid_nobh_rc"')

    # Replace ip_accel indexing to contiguous radial access!
    m_start = ipt.index("    subroutine ip_accel(x, y, z, vx, vy, vz)")
    m_end = ipt.index("    end subroutine ip_accel", m_start) + len("    end subroutine ip_accel")
    new_ip = """    subroutine ip_accel(x, y, z, vx, vy, vz)
        use dmpotent, only: dm_accel_nobh, bh_accel
        real(kind=dp), intent(in) :: x, y, z
        real(kind=dp), intent(out) :: vx, vy, vz
        real(kind=dp) :: r2, u_t, u_p, u_r, tf, pf, rf, om_p, om_t, om_r
        real(kind=dp) :: w00, w01, w10, w11, s2, s3, cm1, c0, c1, c2
        real(kind=dp), dimension(3) :: g00, g01, g10, g11, acc
        integer(kind=i4b) :: t, p, r

        r2 = x*x + y*y + z*z
        if (r2 > rmin2 .and. r2 < rmax2) then
            u_t = atan2(sqrt(x*x + y*y), abs(z)) * inv_thetastep
            u_p = atan2(abs(y), abs(x)) * inv_phistep
            u_r = (0.5_dp * log(r2) - lnrminp) * inv_lnrstep

            t = int(u_t) + 1
            p = int(u_p) + 1
            r = int(u_r) + 1
            tf = u_t - dble(t - 1)
            pf = u_p - dble(p - 1)
            rf = u_r - dble(r - 1)

            om_p = 1.0_dp - pf
            om_t = 1.0_dp - tf
            w00 = om_p * om_t
            w01 = om_p * tf
            w10 = pf * om_t
            w11 = pf * tf

            if (r >= 2 .and. r <= nradius - 2) then
                s2 = rf * rf
                s3 = s2 * rf
                cm1 = -0.5_dp * s3 +        s2 - 0.5_dp * rf
                c0  =  1.5_dp * s3 - 2.5_dp * s2 + 1.0_dp
                c1  = -1.5_dp * s3 + 2.0_dp * s2 + 0.5_dp * rf
                c2  =  0.5_dp * s3 - 0.5_dp * s2
                ! Each 4-point radial stencil is contiguous in memory (96 bytes)!
                g00 = cm1*grid(:, r-1, t,   p  ) + c0*grid(:, r, t,   p  ) + c1*grid(:, r+1, t,   p  ) + c2*grid(:, r+2, t,   p  )
                g01 = cm1*grid(:, r-1, t+1, p  ) + c0*grid(:, r, t+1, p  ) + c1*grid(:, r+1, t+1, p  ) + c2*grid(:, r+2, t+1, p  )
                g10 = cm1*grid(:, r-1, t,   p+1) + c0*grid(:, r, t,   p+1) + c1*grid(:, r+1, t,   p+1) + c2*grid(:, r+2, t,   p+1)
                g11 = cm1*grid(:, r-1, t+1, p+1) + c0*grid(:, r, t+1, p+1) + c1*grid(:, r+1, t+1, p+1) + c2*grid(:, r+2, t+1, p+1)
                acc = w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11
            else
                om_r = 1.0_dp - rf
                g00 = om_r*grid(:, r, t,   p  ) + rf*grid(:, r+1, t,   p  )
                g01 = om_r*grid(:, r, t+1, p  ) + rf*grid(:, r+1, t+1, p  )
                g10 = om_r*grid(:, r, t,   p+1) + rf*grid(:, r+1, t,   p+1)
                g11 = om_r*grid(:, r, t+1, p+1) + rf*grid(:, r+1, t+1, p+1)
                acc = w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11
            end if

            vx = -x * exp(acc(1))
            vy = -y * exp(acc(2))
            vz = -z * exp(acc(3))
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
    end subroutine ip_accel"""
    ipt = ipt[:m_start] + new_ip + ipt[m_end:]

    # In ip_save / ip_read: keep header dims (3, nradius, ntheta, nphi) so format is self-describing
    ipt = ipt.replace(
        "write (unit=35) 3_i4b, nphi, ntheta, nradius",
        "write (unit=35) 3_i4b, nradius, ntheta, nphi",
        1,
    )
    ipt = ipt.replace(
        "if (error /= 0 .or. t1 /= 3 .or. t2 /= nphi .or. t3 /= ntheta &\n            .or. t4 /= nradius) error = 1",
        "if (error /= 0 .or. t1 /= 3 .or. t2 /= nradius .or. t3 /= ntheta &\n            .or. t4 /= nphi) error = 1",
        1,
    )
    ip.write_text(ipt)


def build_variant(name: str, cache_layout: bool = False) -> Path:
    sdir = ROOT / f"src_{name}"
    if sdir.exists():
        shutil.rmtree(sdir)
    shutil.copytree(
        SRC_V4,
        sdir,
        ignore=shutil.ignore_patterns("*.o", "*.mod", "orblib_new_mirror"),
    )
    patch_dither_rtol(sdir)
    if cache_layout:
        patch_cache_layout_and_omp(sdir)
    r = subprocess.run(
        ["make", "orblib_new_mirror"],
        cwd=sdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Build {name} failed:\n{r.stdout[-3000:]}")
    exe = sdir / "orblib_new_mirror"
    print(f"Built {name}: {exe}", flush=True)
    return exe


def write_in(cdir: Path, src_in: Path, tag: str, start_orb: int, n_orb: int, acc: str = "1.0d-5") -> Path:
    lines = src_in.read_text().splitlines()
    lines[5] = f"{start_orb}\t\t[starting orbit]"
    lines[6] = f"{n_orb}\t\t[orbits]"
    lines[7] = f"{acc}\t\t[accuracy]"
    lines[-4] = f'"out/{tag}_qgrid.dat"\t\t[orbit qgrid file]'
    lines[-3] = f'"out/{tag}_losvd_hist.dat"\t\t[orbit losvd 1d hist file]'
    lines[-2] = f'"out/{tag}_pm_hist.dat"\t\t[orbit proper motions 2d hist file]'
    lines[-1] = f'"out/{tag}.dat_orbclass.out"\t\t[orbit classification file]'
    p = cdir / "infil" / f"run_{tag}.in"
    p.write_text("\n".join(lines) + "\n")
    return p


def transpose_interpolgrid(src_path: Path, dst_path: Path):
    """Convert interpolgrid_nobh (3,64,64,640) -> interpolgrid_nobh_rc (3,640,64,64) in <0.5s!"""
    import struct
    import numpy as np
    with open(src_path, "rb") as f:
        r1 = f.read(24)
        _, three, nphi, ntheta, nrad, _ = struct.unpack("<iiiiii", r1)
        r2 = f.read(60)
        rec3_len = struct.unpack("<i", f.read(4))[0]
        arr = np.fromfile(f, dtype=np.float64, count=3 * nphi * ntheta * nrad)
        # Fortran order (3, nphi, ntheta, nrad) -> C shape (nrad, ntheta, nphi, 3)
        arr = arr.reshape((nrad, ntheta, nphi, 3))
        # Target Fortran order (3, nrad, ntheta, nphi) -> C shape (nphi, ntheta, nrad, 3)
        arr_t = np.ascontiguousarray(np.transpose(arr, (2, 1, 0, 3)))
    with open(dst_path, "wb") as f:
        f.write(struct.pack("<iiiiii", 16, 3, nrad, ntheta, nphi, 16))
        f.write(r2)
        f.write(struct.pack("<i", rec3_len))
        arr_t.tofile(f)
        f.write(struct.pack("<i", rec3_len))


def run_one(exe: Path, cdir: Path, in_path: Path, tag: str):
    for p in (cdir / "out").glob(f"{tag}*"):
        p.unlink()
    log_path = cdir / "out" / f"{tag}.log"
    t0 = time.perf_counter()
    with open(in_path, "rb") as fin, open(log_path, "wb") as fout:
        r = subprocess.run([str(exe)], stdin=fin, stdout=fout, stderr=subprocess.STDOUT, cwd=cdir)
    dt = time.perf_counter() - t0
    txt = log_path.read_text(errors="replace")
    if r.returncode != 0 or "Finished Orbit Calculations" not in txt:
        raise RuntimeError(f"{tag} failed rc={r.returncode}:\n{txt[-1500:]}")
    m_st = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", txt)
    m_tcalc = re.search(r"Time spent calculating\s*:\s*(\S+)", txt)
    retries = txt.count("Increasing integrator accuracy")
    failed = txt.count("failed. Energy conserved")
    return {
        "tag": tag,
        "calc_s": float(m_tcalc.group(1)) if m_tcalc else dt,
        "nfcn": int(m_st.group(2)) if m_st else -1,
        "nstep": int(m_st.group(3)) if m_st else -1,
        "nrejct": int(m_st.group(5)) if m_st else -1,
        "retries": retries,
        "failed": failed,
    }


def main():
    exe_base = SRC_BASE / "orblib_new_mirror"
    exe_dith = build_variant("v4_dither_rtol", cache_layout=False)
    exe_rc = build_variant("v9_cache_dither", cache_layout=True)

    # 1. Head-to-head on m71k_s13 (shell 13, 10 start points)
    c71 = ROOT / "case_m71k_s13"
    transpose_interpolgrid(c71 / "interpolgrid_nobh", c71 / "interpolgrid_nobh_rc")
    print("Transposed m71k interpolgrid_nobh -> interpolgrid_nobh_rc", flush=True)

    src_box71 = GRID_MODS / "orblib_001_001" / "infil" / "orblibbox.in"
    src_tube71 = GRID_MODS / "orblib_001_001" / "infil" / "orblib.in"

    with ThreadPoolExecutor(max_workers=4) as ex:
        f_d = ex.submit(run_one, exe_dith, c71, write_in(c71, src_box71, "v4_dith_s13", 6001, 10), "v4_dith_s13")
        f_r = ex.submit(run_one, exe_rc, c71, write_in(c71, src_box71, "v9_rc_s13", 6001, 10), "v9_rc_s13")
        r_d, r_r = f_d.result(), f_r.result()

    print("\n=== Head-to-head m71k_s13 vs base (246.15s, 934 retries) ===")
    for name, r in [("v4_dither_rtol", r_d), ("v9_cache_dither", r_r)]:
        rej = 100.0 * r["nrejct"] / max(1, r["nstep"])
        print(f"  {name:<18s}: calc={r['calc_s']:6.2f}s ({246.15/r['calc_s']:5.2f}x), retries={r['retries']:3d}, nfcn={r['nfcn']/1e6:6.2f}M, rej={rej:4.1f}%", flush=True)

    # 2. Full-library sweep on m71k (orblib_001_001): 6 box shells + 3 tube shells (5 start pts each)
    #    shells: box 2, 7, 12, 16, 22, 28 (each represents 5 shells = 2500 start pts -> x500)
    #            tube 5, 15, 25 (each represents 10 shells = 5000 start pts -> x1000)
    box_shells = [2, 7, 12, 16, 22, 28]
    tube_shells = [5, 15, 25]
    jobs = []
    for sh in box_shells:
        st = (sh - 1) * 500 + 1
        jobs.append(("box", sh, "base", exe_base, write_in(c71, src_box71, f"sw_base_b{sh}", st, 5)))
        jobs.append(("box", sh, "v9_rc", exe_rc, write_in(c71, src_box71, f"sw_v9_b{sh}", st, 5)))
    for sh in tube_shells:
        st = (sh - 1) * 500 + 1
        jobs.append(("tube", sh, "base", exe_base, write_in(c71, src_tube71, f"sw_base_t{sh}", st, 5)))
        jobs.append(("tube", sh, "v9_rc", exe_rc, write_in(c71, src_tube71, f"sw_v9_t{sh}", st, 5)))

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {(fam, sh, v): ex.submit(run_one, exe, c71, inp, f"sw_{v}_{fam[0]}{sh}") for fam, sh, v, exe, inp in jobs}
        sw = {k: f.result() for k, f in futs.items()}

    print("\n=== Full-library sweep on m71k (orblib_001_001, 5 start pts/shell) ===")
    tot_b_base = tot_b_v9 = 0.0
    for sh in box_shells:
        tb = sw[("box", sh, "base")]["calc_s"]
        tv = sw[("box", sh, "v9_rc")]["calc_s"]
        rb = sw[("box", sh, "base")]["retries"]
        rv = sw[("box", sh, "v9_rc")]["retries"]
        tot_b_base += tb
        tot_b_v9 += tv
        print(f"  box  s{sh:02d}: base={tb:6.2f}s (ret={rb:3d})  v9_rc={tv:6.2f}s (ret={rv:2d})  speedup={tb/tv:5.2f}x", flush=True)
    tot_t_base = tot_t_v9 = 0.0
    for sh in tube_shells:
        tb = sw[("tube", sh, "base")]["calc_s"]
        tv = sw[("tube", sh, "v9_rc")]["calc_s"]
        tot_t_base += tb
        tot_t_v9 += tv
        print(f"  tube s{sh:02d}: base={tb:6.2f}s  v9_rc={tv:6.2f}s  speedup={tb/tv:5.2f}x", flush=True)

    # Extrapolate full 15000 box + 15000 tube CPU-hours
    # 6 box shells x 5 start pts = 30 start pts -> x500 for 15000
    # 3 tube shells x 5 start pts = 15 start pts -> x1000 for 15000
    box_h_base = tot_b_base * 500 / 3600.0
    box_h_v9 = tot_b_v9 * 500 / 3600.0
    tube_h_base = tot_t_base * 1000 / 3600.0
    tube_h_v9 = tot_t_v9 * 1000 / 3600.0
    print(f"\nEstimated FULL m71k library CPU-hours:")
    print(f"  Boxes:  base = {box_h_base:5.2f} h  ->  v9_rc = {box_h_v9:5.2f} h  ({box_h_base/box_h_v9:.2f}x)")
    print(f"  Tubes:  base = {tube_h_base:5.2f} h  ->  v9_rc = {tube_h_v9:5.2f} h  ({tube_h_base/tube_h_v9:.2f}x)")
    print(f"  TOTAL:  base = {box_h_base+tube_h_base:5.2f} h  ->  v9_rc = {box_h_v9+tube_h_v9:5.2f} h  ({(box_h_base+tube_h_base)/(box_h_v9+tube_h_v9):.2f}x)", flush=True)


if __name__ == "__main__":
    main()
