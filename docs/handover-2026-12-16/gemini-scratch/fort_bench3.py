#!/usr/bin/env python3
"""Round-3 targeted diagnostic on m71k_s13:
  1. v4_cubicr at 1e-7 (does 1e-7 drop retries to 0?)
  2. v7_vec_atol (v4_cubicr + ITOL=1 vector ATOL scaled by softl_km & vcirc)
  3. v8_exact_grid (v4_cubicr + check why energy drifts at 1e-5/1e-6 by printing
     per-attempt dE/E, NFCN, NSTEP, NREJCT for orbit 6001 dither 1!)
"""
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat/dr4std/inv/fort_prof")
SRC_V4 = ROOT / "src_v4_bh_core_cubicr"


def build_vec_atol(name: str, use_rcirc: bool = False) -> Path:
    sdir = ROOT / f"src_{name}"
    if sdir.exists():
        shutil.rmtree(sdir)
    shutil.copytree(
        SRC_V4,
        sdir,
        ignore=shutil.ignore_patterns("*.o", "*.mod", "orblib_new_mirror"),
    )
    f = sdir / "orblib_f_new_mirror.f90"
    txt = f.read_text()
    # Change RTOL, ATOL from scalar to dimension(6) with ITOL=1
    assert "        real(kind=dp) :: X, Xend, RTOL, ATOL" in txt, "Xend line not found"
    txt = txt.replace(
        "        real(kind=dp) :: X, Xend, RTOL, ATOL",
        "        real(kind=dp) :: X, Xend, RTOL(6), ATOL(6)",
        1,
    )
    scale_r = "rcirc(orbit)" if use_rcirc else "softl_km"
    old_tol = """        ITOL = 0 ! Tolerances are scalars
        RTOL = integrator_accuracy
        ATOL = integrator_accuracy!/10000.0_dp"""
    new_tol = f"""        ITOL = 1 ! Vector tolerances scaled to physical units
        RTOL(:) = integrator_accuracy
        ATOL(1:3) = integrator_accuracy * {scale_r}
        ATOL(4:6) = integrator_accuracy * vcirc(orbit)"""
    assert old_tol in txt, "old_tol not found"
    txt = txt.replace(old_tol, new_tol, 1)
    # Fix scalar RTOL references in NMAX and give-up check
    txt = txt.replace("1.0_dp/RTOL*integrator_n_orbits/200", "1.0_dp/RTOL(1)*integrator_n_orbits/200", 1)
    txt = txt.replace("if (RTOL .lt. 1e-10_dp) then", "if (RTOL(1) .lt. 1e-10_dp) then", 1)
    if not use_rcirc:
        txt = txt.replace(
            "    subroutine real_integrator(orbit, pos, vel)\n",
            "    subroutine real_integrator(orbit, pos, vel)\n        use initial_parameters, only: softl_km\n",
            1,
        )
    f.write_text(txt)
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


def make_in(cdir: Path, base_in_path: Path, tag: str, acc: str) -> Path:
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
    m_st = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", txt)
    m_rmin = re.search(r"inside the interpolation:\s+(\d+)", txt)
    m_tcalc = re.search(r"Time spent calculating\s*:\s*(\S+)", txt)
    retries = txt.count("Increasing integrator accuracy")
    failed = txt.count("failed. Energy conserved")
    return {
        "tag": tag,
        "calc_s": float(m_tcalc.group(1)) if m_tcalc else dt,
        "nfcn": int(m_st.group(2)) if m_st else -1,
        "nstep": int(m_st.group(3)) if m_st else -1,
        "nrejct": int(m_st.group(5)) if m_st else -1,
        "rmin": int(m_rmin.group(1)) if m_rmin else -1,
        "retries": retries,
        "failed": failed,
    }


def main():
    exe_v4 = SRC_V4 / "orblib_new_mirror"
    exe_v7 = build_vec_atol("v7_vec_atol_soft", use_rcirc=False)
    exe_v8 = build_vec_atol("v8_vec_atol_rcirc", use_rcirc=True)

    cdir = ROOT / "case_m71k_s13"
    base_in = cdir / "infil" / "run_base.in"

    runs = [
        ("v4_cubicr_a7", exe_v4, "1.0d-7"),
        ("v7_atol_soft_a5", exe_v7, "1.0d-5"),
        ("v7_atol_soft_a6", exe_v7, "1.0d-6"),
        ("v8_atol_rcirc_a5", exe_v8, "1.0d-5"),
        ("v8_atol_rcirc_a6", exe_v8, "1.0d-6"),
        ("v8_atol_rcirc_a7", exe_v8, "1.0d-7"),
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            tag: ex.submit(run_one, exe, cdir, make_in(cdir, base_in, tag, acc), tag)
            for tag, exe, acc in runs
        }
        results = {tag: fut.result() for tag, fut in futs.items()}

    base_t = 246.15
    print(f"\n=== m71k_s13 round-3 vs base ({base_t:.2f}s) ===")
    print(f"{'variant':<18s} {'calc_s':>8s} {'vs_base':>8s} {'retries':>8s} {'fail':>5s} {'nfcn(M)':>9s} {'rej%':>6s} {'count_Rmin':>11s}")
    for tag, _, _ in runs:
        r = results[tag]
        rej_pct = 100.0 * r["nrejct"] / max(1, r["nstep"])
        print(
            f"{tag:<18s} {r['calc_s']:8.2f} {base_t / r['calc_s']:7.2f}x "
            f"{r['retries']:8d} {r['failed']:5d} {r['nfcn']/1e6:9.2f} "
            f"{rej_pct:5.1f}% {r['rmin']:11d}",
            flush=True,
        )


if __name__ == "__main__":
    main()
