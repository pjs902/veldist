#!/usr/bin/env python3
"""Second-round Fortran speedup benchmark on m71k_s13 (and m3k_s9 once ready),
reusing the already-built interpolgrid_nobh!

Variants tested (all keep exact 0.01" Plummer softening & same physics):
  - v3_bh_core:              exact analytic Plummer BH + 3-const harmonic core for r<=rmin
  - v4_bh_core_cubicr:       v3 + C^1 Catmull-Rom cubic interpolation in ln(r)
  - v5_bh_core_dopri5:       v3 + 5th-order DOPRI5 (6 RHS/step vs 15 for DOP853)
  - v6_bh_core_cubicr_dp5:   v4 + DOPRI5
  - Also test v3 and v5 at accuracy=1e-6 to check retry elimination!
"""
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/fort_prof")
SRC_V2 = ROOT / "src_v2_exact_bh"


def build_from_v2(name: str, cubic_r: bool = False, use_dopri5: bool = False) -> Path:
    sdir = ROOT / f"src_{name}"
    if sdir.exists():
        shutil.rmtree(sdir)
    shutil.copytree(
        SRC_V2,
        sdir,
        ignore=shutil.ignore_patterns("*.o", "*.mod", "orblib_new_mirror"),
    )

    # 1. Patch interpolpotent.f90: add harmonic core for r<=rmin + optional cubic in r
    ip = sdir / "interpolpotent.f90"
    ipt = ip.read_text()
    ipt = ipt.replace(
        "    real(kind=dp), private::inv_thetastep, inv_phistep, inv_lnrstep, lnrminp",
        "    real(kind=dp), private::inv_thetastep, inv_phistep, inv_lnrstep, lnrminp\n"
        "    real(kind=dp), private::core_ax, core_ay, core_az",
        1,
    )
    init_old = """    subroutine ip_init_recip()
        inv_thetastep = 1.0_dp / thetastep
        inv_phistep = 1.0_dp / phistep
        lnrminp = rlogminp * log(10.0_dp)
        inv_lnrstep = 1.0_dp / (rlogstep * log(10.0_dp))
    end subroutine ip_init_recip"""
    init_new = """    subroutine ip_init_recip()
        use dmpotent, only: dm_accel_nobh
        real(kind=dp) :: r_eps, tx, ty, tz
        inv_thetastep = 1.0_dp / thetastep
        inv_phistep = 1.0_dp / phistep
        lnrminp = rlogminp * log(10.0_dp)
        inv_lnrstep = 1.0_dp / (rlogstep * log(10.0_dp))
        r_eps = 1.0e-3_dp * sqrt(rmin2)
        call dm_accel_nobh(r_eps, 0.0_dp, 0.0_dp, tx, ty, tz)
        core_ax = -tx / r_eps
        call dm_accel_nobh(0.0_dp, r_eps, 0.0_dp, tx, ty, tz)
        core_ay = -ty / r_eps
        call dm_accel_nobh(0.0_dp, 0.0_dp, r_eps, tx, ty, tz)
        core_az = -tz / r_eps
        print *, "  * Harmonic core (nobh) omega^2:", core_ax, core_ay, core_az
    end subroutine ip_init_recip"""
    assert init_old in ipt, "ip_init_recip not found"
    ipt = ipt.replace(init_old, init_new, 1)

    m_start = ipt.index("    subroutine ip_accel(x, y, z, vx, vy, vz)")
    m_end = ipt.index("    end subroutine ip_accel", m_start) + len("    end subroutine ip_accel")
    if cubic_r:
        new_ip = """    subroutine ip_accel(x, y, z, vx, vy, vz)
        use dmpotent, only: dm_accel_nobh, bh_accel
        real(kind=dp), intent(in) :: x, y, z
        real(kind=dp), intent(out) :: vx, vy, vz
        real(kind=dp) :: r2, u_t, u_p, u_r, tf, pf, rf, om_p, om_t, om_r
        real(kind=dp) :: w00, w01, w10, w11, s2, s3, cm1, c0, c1, c2
        real(kind=dp), dimension(3) :: am1, a0, a1, a2, acc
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

            a0 = w00 * grid(:, p, t, r)     + w01 * grid(:, p, t + 1, r) + &
                 w10 * grid(:, p + 1, t, r) + w11 * grid(:, p + 1, t + 1, r)
            a1 = w00 * grid(:, p, t, r + 1)     + w01 * grid(:, p, t + 1, r + 1) + &
                 w10 * grid(:, p + 1, t, r + 1) + w11 * grid(:, p + 1, t + 1, r + 1)

            if (r >= 2 .and. r <= nradius - 2) then
                am1 = w00 * grid(:, p, t, r - 1)     + w01 * grid(:, p, t + 1, r - 1) + &
                      w10 * grid(:, p + 1, t, r - 1) + w11 * grid(:, p + 1, t + 1, r - 1)
                a2  = w00 * grid(:, p, t, r + 2)     + w01 * grid(:, p, t + 1, r + 2) + &
                      w10 * grid(:, p + 1, t, r + 2) + w11 * grid(:, p + 1, t + 1, r + 2)
                s2 = rf * rf
                s3 = s2 * rf
                cm1 = -0.5_dp * s3 +        s2 - 0.5_dp * rf
                c0  =  1.5_dp * s3 - 2.5_dp * s2 + 1.0_dp
                c1  = -1.5_dp * s3 + 2.0_dp * s2 + 0.5_dp * rf
                c2  =  0.5_dp * s3 - 0.5_dp * s2
                acc = cm1 * am1 + c0 * a0 + c1 * a1 + c2 * a2
            else
                om_r = 1.0_dp - rf
                acc = om_r * a0 + rf * a1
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
    else:
        new_ip = """    subroutine ip_accel(x, y, z, vx, vy, vz)
        use dmpotent, only: dm_accel_nobh, bh_accel
        real(kind=dp), intent(in) :: x, y, z
        real(kind=dp), intent(out) :: vx, vy, vz
        real(kind=dp) :: r2, u_t, u_p, u_r, tf, pf, rf, om_p, om_t, om_r
        real(kind=dp) :: w00, w01, w10, w11
        real(kind=dp), dimension(3) :: a0, a1, acc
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
            om_r = 1.0_dp - rf

            w00 = om_p * om_t
            w01 = om_p * tf
            w10 = pf * om_t
            w11 = pf * tf

            a0 = w00 * grid(:, p, t, r)     + w01 * grid(:, p, t + 1, r) + &
                 w10 * grid(:, p + 1, t, r) + w11 * grid(:, p + 1, t + 1, r)
            a1 = w00 * grid(:, p, t, r + 1)     + w01 * grid(:, p, t + 1, r + 1) + &
                 w10 * grid(:, p + 1, t, r + 1) + w11 * grid(:, p + 1, t + 1, r + 1)
            acc = om_r * a0 + rf * a1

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
    ip.write_text(ipt)

    # 2. Optional DOPRI5 swap in Makefile
    if use_dopri5:
        mk = sdir / "Makefile"
        mkt = mk.read_text()
        mkt = mkt.replace("DOPCDE = sub/dop853.f\nDOPOBJ = dop853.o", "DOPCDE = sub/dopri5.f\nDOPOBJ = dopri5.o", 1)
        assert "dopri5.f" in mkt
        mk.write_text(mkt)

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
    assert exe.is_file()
    print(f"Built {name}: {exe}", flush=True)
    return exe


def make_in(cdir: Path, base_in_path: Path, tag: str, acc: str = "1.0d-5") -> Path:
    lines = base_in_path.read_text().splitlines()
    lines[7] = f"{acc}\t\t[accuracy]"
    lines[-4] = f'"out/{tag}_qgrid.dat"\t\t[orbit qgrid file]'
    lines[-3] = f'"out/{tag}_losvd_hist.dat"\t\t[orbit losvd 1d hist file]'
    lines[-2] = f'"out/{tag}_pm_hist.dat"\t\t[orbit proper motions 2d hist file]'
    lines[-1] = f'"out/{tag}.dat_orbclass.out"\t\t[orbit classification file]'
    p = cdir / "infil" / f"run_{tag}.in"
    p.write_text("\n".join(lines) + "\n")
    return p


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
    m_max = re.search(r"Max relative acceleration error\s+(\S+)", txt)
    m_mean = re.search(r"Mean relative acceleration error\s+(\S+)", txt)
    m_st = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", txt)
    m_rmin = re.search(r"inside the interpolation:\s+(\d+)", txt)
    m_tcalc = re.search(r"Time spent calculating\s*:\s*(\S+)", txt)
    retries = txt.count("Increasing integrator accuracy")
    failed = txt.count("failed. Energy conserved")
    return {
        "tag": tag,
        "wall_s": dt,
        "calc_s": float(m_tcalc.group(1)) if m_tcalc else dt,
        "max_err": float(m_max.group(1)) if m_max else float("nan"),
        "mean_err": float(m_mean.group(1)) if m_mean else float("nan"),
        "nfcn": int(m_st.group(2)) if m_st else -1,
        "nstep": int(m_st.group(3)) if m_st else -1,
        "nrejct": int(m_st.group(5)) if m_st else -1,
        "rmin": int(m_rmin.group(1)) if m_rmin else -1,
        "retries": retries,
        "failed": failed,
    }


def main():
    specs = [
        ("v3_bh_core", False, False),
        ("v4_bh_core_cubicr", True, False),
        ("v5_bh_core_dopri5", False, True),
        ("v6_bh_core_cubicr_dp5", True, True),
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        exes = dict(zip([s[0] for s in specs], ex.map(lambda s: build_from_v2(*s), specs)))

    cdir = ROOT / "case_m71k_s13"
    base_in = cdir / "infil" / "run_base.in"
    assert (cdir / "interpolgrid_nobh").is_file(), "interpolgrid_nobh missing"

    runs = [
        ("v3_bh_core_a5", exes["v3_bh_core"], "1.0d-5"),
        ("v4_cubicr_a5", exes["v4_bh_core_cubicr"], "1.0d-5"),
        ("v5_dopri5_a5", exes["v5_bh_core_dopri5"], "1.0d-5"),
        ("v6_cubicr_dp5_a5", exes["v6_bh_core_cubicr_dp5"], "1.0d-5"),
        ("v3_bh_core_a6", exes["v3_bh_core"], "1.0d-6"),
        ("v5_dopri5_a6", exes["v5_bh_core_dopri5"], "1.0d-6"),
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            tag: ex.submit(run_one, exe, cdir, make_in(cdir, base_in, tag, acc), tag)
            for tag, exe, acc in runs
        }
        results = {tag: fut.result() for tag, fut in futs.items()}

    base_t = 246.15  # measured in fort_prof5_n13 on this exact case
    print(f"\n=== m71k_s13 vs base (base = {base_t:.2f}s, 934 retries, 1332.7M nfcn, 46.3% rej) ===")
    print(f"{'variant':<18s} {'calc_s':>8s} {'vs_base':>8s} {'retries':>8s} {'fail':>5s} {'nfcn(M)':>9s} {'rej%':>6s} {'count_Rmin':>11s} {'max_err':>10s} {'mean_err':>10s}")
    for tag, _, _ in runs:
        r = results[tag]
        rej_pct = 100.0 * r["nrejct"] / max(1, r["nstep"])
        print(
            f"{tag:<18s} {r['calc_s']:8.2f} {base_t / r['calc_s']:7.2f}x "
            f"{r['retries']:8d} {r['failed']:5d} {r['nfcn']/1e6:9.2f} "
            f"{rej_pct:5.1f}% {r['rmin']:11d} {r['max_err']:10.2e} {r['mean_err']:10.2e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
