#!/usr/bin/env python3
"""Build and benchmark 4 Fortran variants of orblib_new_mirror on real dr4grid orbits:
  - base:            unmodified + DOP853 NFCN/NSTEP/NACCPT/NREJCT + ip_stop counters
  - v1_fast_ip:      zero-physics-change fast ip_accel + skip V0==0 in tp_accel + -flto
  - v2_exact_bh:     v1 + analytic Plummer IMBH outside interpolgrid (interpolgrid_nobh)
  - v3_exact_bh_tp:  v2 + inner_approx=0.01 in triaxpotent (analytic accin inside r/sigma<0.01)

Runs on 10 box start points (270 orbits) from:
  (A) orblib_001_001 shell 13 (M_BH=71.2k, start=6001, peak retry shell)
  (B) orblib_000_000 shell  9 (M_BH=3.5k,  start=4001, peak retry shell)
"""
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC_ORIG = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/dynamite-escape-feasibility/legacy_fortran")
GRID_MODS = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/grid/NGC5139_output/models")
ROOT = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/fort_prof")


def add_diag_counters(src_dir: Path):
    """Instrument orblib_f_new_mirror.f90 to accumulate DOP853 NFCN/NSTEP/NACCPT/NREJCT
    and call ip_stop() in integrator_stop() so count_Rmin/count_Rmax are printed."""
    f = src_dir / "orblib_f_new_mirror.f90"
    txt = f.read_text()

    # Add 64-bit counters in module integrator
    txt = txt.replace(
        "    integer(kind=i4b), public :: totalnotregularizable",
        "    integer(kind=i4b), public :: totalnotregularizable\n"
        "    integer(kind=8), private :: tot_nfcn = 0, tot_nstep = 0, tot_naccpt = 0, tot_nrejct = 0, tot_calls = 0",
        1,
    )
    # Accumulate right after CALL DOP853(...)
    target = "            ! compute final energy"
    repl = (
        "            tot_nfcn = tot_nfcn + int(IWORK(17), 8)\n"
        "            tot_nstep = tot_nstep + int(IWORK(18), 8)\n"
        "            tot_naccpt = tot_naccpt + int(IWORK(19), 8)\n"
        "            tot_nrejct = tot_nrejct + int(IWORK(20), 8)\n"
        "            tot_calls = tot_calls + 1_8\n"
        "            ! compute final energy"
    )
    assert target in txt, "DOP853 target not found"
    txt = txt.replace(target, repl, 1)

    # Print counters and call ip_stop() in integrator_stop()
    stop_t = "        close (unit=30)\n    end subroutine integrator_stop"
    stop_r = (
        "        close (unit=30)\n"
        "        print '(A,5I14)', '  * DOP853_STATS calls nfcn nstep naccpt nrejct: ', &\n"
        "            tot_calls, tot_nfcn, tot_nstep, tot_naccpt, tot_nrejct\n"
        "        call ip_stop()\n"
        "    end subroutine integrator_stop"
    )
    assert stop_t in txt, "integrator_stop target not found"
    txt = txt.replace(stop_t, stop_r, 1)

    # Import ip_stop in integrator_stop
    s2_t = "    subroutine integrator_stop()\n        !---"
    s2_r = "    subroutine integrator_stop()\n        use interpolpot, only: ip_stop\n        !---"
    assert s2_t in txt, "integrator_stop header not found"
    txt = txt.replace(s2_t, s2_r, 1)

    f.write_text(txt)


def patch_fast_ip_and_tp(src_dir: Path, exact_bh: bool = False, fast_inner_approx: bool = False):
    """Apply fast ip_accel, skip V0==0 in tp_accel, -flto, and optional exact_bh / inner_approx."""
    # 1. Makefile: drop unsupported -ftree-loop-linear; add -flto
    mk = src_dir / "Makefile"
    mkt = mk.read_text()
    mkt = mkt.replace("-ftree-loop-linear", "")
    mkt = mkt.replace(
        "   flags +=    -funroll-loops",
        "   flags +=    -funroll-loops -flto",
        1,
    )
    mk.write_text(mkt)

    # 2. triaxpotent.f90: skip zero-mass Gaussians (V0(i) == 0); optionally inner_approx=0.01
    tp = src_dir / "triaxpotent.f90"
    tpt = tp.read_text()
    assert "do i = 1, ngauss_mge\n\n            if (d2 < (inner_approx*sigintr_km(i))**2) then" in tpt
    tpt = tpt.replace(
        "        do i = 1, ngauss_mge\n\n            if (d2 < (inner_approx*sigintr_km(i))**2) then",
        "        do i = 1, ngauss_mge\n            if (V0(i) == 0.0_dp) cycle\n\n            if (d2 < (inner_approx*sigintr_km(i))**2) then",
        1,
    )
    if fast_inner_approx:
        tpt = tpt.replace(
            "real(kind=dp), private, parameter :: inner_approx = 0.0001",
            "real(kind=dp), private, parameter :: inner_approx = 0.01_dp",
            1,
        )
    tp.write_text(tpt)

    # 3. dmpotent.f90: if exact_bh, add dm_accel_nobh and bh_accel
    if exact_bh:
        dm = src_dir / "dmpotent.f90"
        dmt = dm.read_text()
        dmt = dmt.replace(
            "    public:: dm_accel",
            "    public:: dm_accel, dm_accel_nobh, bh_accel",
            1,
        )
        # Extract dm_accel body and add dm_accel_nobh + bh_accel before end module dmpotent
        m_start = dmt.index("    subroutine dm_accel(x, y, z, vx, vy, vz)")
        m_end = dmt.index("    end subroutine dm_accel", m_start) + len("    end subroutine dm_accel")
        dm_accel_code = dmt[m_start:m_end]
        nobh_code = dm_accel_code.replace(
            "subroutine dm_accel(x, y, z, vx, vy, vz)",
            "subroutine dm_accel_nobh(x, y, z, vx, vy, vz)",
            1,
        ).replace(
            "end subroutine dm_accel",
            "end subroutine dm_accel_nobh",
            1,
        )
        bh_lines = (
            "        ! Add Plummer style blackhole.\n"
            "        t = -grav_const_km*xmbh*(d2 + softl_km*softl_km)**(-3.0_dp/2.0)\n"
            "        vx = vx + x*t\n"
            "        vy = vy + y*t\n"
            "        vz = vz + z*t"
        )
        assert bh_lines in nobh_code, "BH lines not found in dm_accel"
        nobh_code = nobh_code.replace(bh_lines, "        ! Plummer BH added analytically in ip_accel", 1)
        bh_sub = """
    subroutine bh_accel(x, y, z, r2, vx, vy, vz)
        real(kind=dp), intent(in) :: x, y, z, r2
        real(kind=dp), intent(inout) :: vx, vy, vz
        real(kind=dp) :: d, t
        d = r2 + softl_km*softl_km
        t = -grav_const_km*xmbh/(d*sqrt(d))
        vx = vx + x*t
        vy = vy + y*t
        vz = vz + z*t
    end subroutine bh_accel
"""
        dmt = dmt.replace("end module dmpotent", "\n" + nobh_code + "\n" + bh_sub + "\nend module dmpotent", 1)
        dm.write_text(dmt)

    # 4. interpolpotent.f90: fast ip_accel (+ optional exact_bh)
    ip = src_dir / "interpolpotent.f90"
    ipt = ip.read_text()
    ipt = ipt.replace(
        "    real(kind=dp), private::thetastep, phistep, rlogstep, rlogminp, rmin2, rmax2",
        "    real(kind=dp), private::thetastep, phistep, rlogstep, rlogminp, rmin2, rmax2\n"
        "    real(kind=dp), private::inv_thetastep, inv_phistep, inv_lnrstep, lnrminp",
        1,
    )
    ipt = ipt.replace(
        "    integer(kind=i4b), private :: count_Rmin, count_Rmax",
        "    integer(kind=8), private :: count_Rmin = 0, count_Rmax = 0",
        1,
    )

    # Initialize reciprocals right after ip_read or ip_setup_grid
    for hook in ("        if (error == 0) call ip_testaccuracy(error)",):
        ipt = ipt.replace(
            hook,
            "        if (error == 0) then\n"
            "            call ip_init_recip()\n"
            "            call ip_testaccuracy(error)\n"
            "        end if",
        )
    ipt = ipt.replace(
        "            call ip_setup_grid()\n            call ip_save()",
        "            call ip_setup_grid()\n            call ip_init_recip()\n            call ip_save()",
    )

    if exact_bh:
        ipt = ipt.replace(
            "        use dmpotent, only: dm_setup, dm_accel",
            "        use dmpotent, only: dm_setup, dm_accel_nobh",
            1,
        )
        ipt = ipt.replace(
            "                    call dm_accel(x, y, z, vx, vy, vz)",
            "                    call dm_accel_nobh(x, y, z, vx, vy, vz)",
            1,
        )
        ipt = ipt.replace('file="interpolgrid"', 'file="interpolgrid_nobh"')

    # Replace ip_accel completely with factored fast version (+ optional exact_bh)
    m_start = ipt.index("    subroutine ip_accel(x, y, z, vx, vy, vz)")
    m_end = ipt.index("    end subroutine ip_accel") + len("    end subroutine ip_accel")
    if exact_bh:
        fast_ip = """    subroutine ip_init_recip()
        inv_thetastep = 1.0_dp / thetastep
        inv_phistep = 1.0_dp / phistep
        lnrminp = rlogminp * log(10.0_dp)
        inv_lnrstep = 1.0_dp / (rlogstep * log(10.0_dp))
    end subroutine ip_init_recip

    subroutine ip_accel(x, y, z, vx, vy, vz)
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
        else
            if (r2 < rmin2) count_Rmin = count_Rmin + 1_8
            if (r2 > rmax2) count_Rmax = count_Rmax + 1_8
            call dm_accel_nobh(x, y, z, vx, vy, vz)
        end if
        call bh_accel(x, y, z, r2, vx, vy, vz)
    end subroutine ip_accel"""
    else:
        fast_ip = """    subroutine ip_init_recip()
        inv_thetastep = 1.0_dp / thetastep
        inv_phistep = 1.0_dp / phistep
        lnrminp = rlogminp * log(10.0_dp)
        inv_lnrstep = 1.0_dp / (rlogstep * log(10.0_dp))
    end subroutine ip_init_recip

    subroutine ip_accel(x, y, z, vx, vy, vz)
        use dmpotent, only: dm_accel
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
        else
            if (r2 < rmin2) count_Rmin = count_Rmin + 1_8
            if (r2 > rmax2) count_Rmax = count_Rmax + 1_8
            call dm_accel(x, y, z, vx, vy, vz)
        end if
    end subroutine ip_accel"""

    ipt = ipt[:m_start] + fast_ip + ipt[m_end:]
    ip.write_text(ipt)


def build_variant(name: str, fast_ip: bool, exact_bh: bool, fast_tp: bool) -> Path:
    sdir = ROOT / f"src_{name}"
    if sdir.exists():
        shutil.rmtree(sdir)
    shutil.copytree(
        SRC_ORIG,
        sdir,
        ignore=shutil.ignore_patterns("galahad*", "*.o", "*.mod", "orblib_new_mirror", "orblib_bar", "orbitstart*", "triaxmass*", "triaxnnls*"),
    )
    # Remove unsupported -ftree-loop-linear on node gfortran
    mk = sdir / "Makefile"
    mk.write_text(mk.read_text().replace("-ftree-loop-linear", ""))
    add_diag_counters(sdir)
    if fast_ip:
        patch_fast_ip_and_tp(sdir, exact_bh=exact_bh, fast_inner_approx=fast_tp)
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


def prepare_case(case_name: str, model_name: str, start_orb: int, n_orb: int) -> Path:
    cdir = ROOT / f"case_{case_name}"
    if cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir(parents=True)
    src_mod = GRID_MODS / model_name
    os.symlink(src_mod / "infil", cdir / "infil_orig")
    (cdir / "infil").mkdir()
    for p in (src_mod / "infil").iterdir():
        if not p.name.startswith("orblib"):
            os.symlink(p, cdir / "infil" / p.name)
    (cdir / "datfil").mkdir()
    os.symlink(src_mod / "datfil" / "begin.dat", cdir / "datfil" / "begin.dat")
    os.symlink(src_mod / "datfil" / "beginbox.dat", cdir / "datfil" / "beginbox.dat")
    os.symlink(src_mod / "interpolgrid", cdir / "interpolgrid")
    (cdir / "out").mkdir()

    # Create base .in template from orblibbox.in
    base_in = (src_mod / "infil" / "orblibbox.in").read_text().splitlines()
    return cdir, base_in


def write_case_in(cdir: Path, base_in: list, tag: str, start_orb: int, n_orb: int) -> Path:
    lines = list(base_in)
    # Line indices in orblibbox.in: 5=starting_orbit, 6=number_orbits, last 4=output paths
    lines[5] = f"{start_orb}\t\t[starting orbit]"
    lines[6] = f"{n_orb}\t\t[orbits]"
    lines[-4] = f'"out/{tag}_qgrid.dat"\t\t[orbit qgrid file]'
    lines[-3] = f'"out/{tag}_losvd_hist.dat"\t\t[orbit losvd 1d hist file]'
    lines[-2] = f'"out/{tag}_pm_hist.dat"\t\t[orbit proper motions 2d hist file]'
    lines[-1] = f'"out/{tag}.dat_orbclass.out"\t\t[orbit classification file]'
    in_path = cdir / "infil" / f"run_{tag}.in"
    in_path.write_text("\n".join(lines) + "\n")
    return in_path


def run_one(exe: Path, cdir: Path, in_path: Path, tag: str):
    for p in (cdir / "out").glob(f"{tag}*"):
        p.unlink()
    log_path = cdir / "out" / f"{tag}.log"
    t0 = time.perf_counter()
    with open(in_path, "rb") as fin, open(log_path, "wb") as fout:
        r = subprocess.run([str(exe)], stdin=fin, stdout=fout, stderr=subprocess.STDOUT, cwd=cdir)
    dt = time.perf_counter() - t0
    txt = log_path.read_text(errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{tag} failed rc={r.returncode}:\n{txt[-1500:]}")
    m_max = re.search(r"Max relative acceleration error\s+(\S+)", txt)
    m_mean = re.search(r"Mean relative acceleration error\s+(\S+)", txt)
    m_st = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", txt)
    m_rmin = re.search(r"inside the interpolation:\s+(\d+)", txt)
    m_rmax = re.search(r"outside the interpolation:\s+(\d+)", txt)
    m_tcalc = re.search(r"Time spent calculating\s*:\s*(\S+)", txt)
    retries = txt.count("Increasing integrator accuracy")
    failed = txt.count("failed. Energy conserved")
    return {
        "tag": tag,
        "wall_s": dt,
        "calc_s": float(m_tcalc.group(1)) if m_tcalc else dt,
        "max_err": float(m_max.group(1)) if m_max else float("nan"),
        "mean_err": float(m_mean.group(1)) if m_mean else float("nan"),
        "calls": int(m_st.group(1)) if m_st else -1,
        "nfcn": int(m_st.group(2)) if m_st else -1,
        "nstep": int(m_st.group(3)) if m_st else -1,
        "naccpt": int(m_st.group(4)) if m_st else -1,
        "nrejct": int(m_st.group(5)) if m_st else -1,
        "rmin": int(m_rmin.group(1)) if m_rmin else -1,
        "rmax": int(m_rmax.group(1)) if m_rmax else -1,
        "retries": retries,
        "failed": failed,
    }


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    variants = [
        ("base", False, False, False),
        ("v1_fast_ip", True, False, False),
        ("v2_exact_bh", True, True, False),
        ("v3_exact_bh_tp", True, True, True),
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        exes = dict(zip([v[0] for v in variants], ex.map(lambda v: build_variant(*v), variants)))

    cases = [
        ("m71k_s13", "orblib_001_001", 6001, 10),
        ("m3k_s9", "orblib_000_000", 4001, 10),
    ]

    for cname, mname, start_orb, n_orb in cases:
        print(f"\n================ {cname} ({mname}, start={start_orb}, n={n_orb}) ================", flush=True)
        cdir, base_in = prepare_case(cname, mname, start_orb, n_orb)

        # Pre-build interpolgrid_nobh once with a 1-orbit warmup so v2 and v3 both read from disk
        warm_in = write_case_in(cdir, base_in, "warm_nobh", start_orb, 1)
        wres = run_one(exes["v3_exact_bh_tp"], cdir, warm_in, "warm_nobh")
        print(f"Prebuilt interpolgrid_nobh in {wres['wall_s']:.1f}s (max_err={wres['max_err']:.2e}, mean_err={wres['mean_err']:.2e})", flush=True)

        # Run all 4 variants in parallel (4 cores)
        in_files = {v[0]: write_case_in(cdir, base_in, v[0], start_orb, n_orb) for v in variants}
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {v[0]: ex.submit(run_one, exes[v[0]], cdir, in_files[v[0]], v[0]) for v in variants}
            results = {k: f.result() for k, f in futs.items()}

        base_t = results["base"]["calc_s"]
        print(f"{'variant':<16s} {'calc_s':>8s} {'speedup':>8s} {'retries':>8s} {'fail':>5s} {'nfcn(M)':>9s} {'rej%':>6s} {'count_Rmin':>11s} {'max_err':>10s} {'mean_err':>10s}")
        for k in [v[0] for v in variants]:
            r = results[k]
            rej_pct = 100.0 * r["nrejct"] / max(1, r["nstep"])
            print(
                f"{k:<16s} {r['calc_s']:8.2f} {base_t / r['calc_s']:7.2f}x "
                f"{r['retries']:8d} {r['failed']:5d} {r['nfcn']/1e6:9.2f} "
                f"{rej_pct:5.1f}% {r['rmin']:11d} {r['max_err']:10.2e} {r['mean_err']:10.2e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
