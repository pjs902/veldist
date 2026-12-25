#!/usr/bin/env python3
"""Tier 1B v2 Ablation: Hoisted Monomial Hermite + Hairer/Gustafsson PI Controller.

Uses resource.getrusage(RUSAGE_CHILDREN) CPU time (immune to shared-node load
jitter) alongside wall time, and compares:
  - base_dop853  : production DOP853 (IOUT=2)
  - dprkn8_v1    : v1 DPRKN8 (unhoisted hermite_eval, I-controller)
  - dprkn8_hoist : v2 DPRKN8 (hoisted monomial Horner Hermite, I-controller)
  - dprkn8_pi    : v2 DPRKN8 (hoisted monomial Horner Hermite + PI controller)

Zero edits to $W/dynamite-turbo or $W/turbo-v4-proto/rkn_bench/.
"""
from __future__ import annotations

import json
import os
import re
import resource
import shutil
import subprocess
import time
from pathlib import Path

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
LF = f"{W}/dynamite-turbo/legacy_fortran"
PROTO = f"{W}/turbo-v4-proto"
RB1 = f"{PROTO}/rkn_bench"
RB2 = f"{PROTO}/rkn_bench_v2"
M00_DIR = f"{PROTO}/m00_bench/NGC5139_output/models/orblib_000_000"

MGE_OBJS = [
    "ran1_nr.o", "numeric_kinds_f.o", "dqxgs.o", "iniparam_f.o",
    "triaxpotent.o", "dmpotent.o", "interpolpotent.o", "ellipint.o",
    "specfunc_beta.o",
]
FFLAGS = ["-O3", "-march=native", "-ffast-math", f"-I{RB2}", f"-I{LF}"]


def _run_timed(cmd, cwd=None, stdin_text=None, env=None):
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    p = subprocess.run(
        cmd, cwd=cwd, input=stdin_text, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
    )
    wall = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    if p.returncode != 0:
        print(f"CMD FAILED ({p.returncode}): {cmd}\n{p.stdout}", flush=True)
        p.check_returncode()
    return wall, cpu, p.stdout


def build_v2():
    os.makedirs(RB2, exist_ok=True)
    shutil.copy2(f"{PROTO}/dprkn_integrators_v2.f90", f"{RB2}/dprkn_integrators_v2.f90")
    _run_timed(["gfortran", *FFLAGS, "-c", "dprkn_integrators_v2.f90"], cwd=RB2)
    _run_timed(["gfortran", *FFLAGS, "-w", "-c", f"{LF}/sub/numrec_arloc.f", "-o", f"{RB2}/numrec_arloc.o"], cwd=RB2)

    orig_orb = Path(f"{LF}/orblib_f_new_mirror.f90").read_text()
    old_call = (
        "            !CALL OF THE SUBROUTINE DOPRI8 ( The dop853 integrator.)\n"
        "            CALL DOP853(N, derivs, X, Y, XEND, RTOL, ATOL, ITOL, SOLOUT, IOUT, &\n"
        "                        WORK, LWORK, IWORK, LIWORK, RPAR, IPAR, IDID)"
    )
    mge_paths = [f"{LF}/{o}" for o in MGE_OBJS] + [f"{RB2}/numrec_arloc.o", f"{RB1}/dop853_lazy.o"]

    for tag, subname in [("dprkn8_hoist", "dprkn8_integrate_i"), ("dprkn8_pi", "dprkn8_integrate")]:
        new_call = (
            "            block\n"
            f"                use dprkn_mod, only: {subname}\n"
            "                real(kind=dp) :: rnd_rkn, xout0_rkn, hlast_rkn\n"
            "                integer(kind=i4b) :: cnt_rkn, nf_rkn, ns_rkn, na_rkn, nr_rkn\n"
            "                real(kind=dp) :: ran1\n"
            "                rnd_rkn = ran1(1)\n"
            "                xout0_rkn = RPAR(2) * (1.0_dp + rnd_rkn)\n"
            f"                call {subname}(Y, XEND, RTOL, ATOL, WORK(7), IWORK(1), &\n"
            "                     RPAR(2), xout0_rkn, integrator_points, pos_t, vel_t, &\n"
            "                     cnt_rkn, nf_rkn, ns_rkn, na_rkn, nr_rkn, hlast_rkn, IDID)\n"
            "                IPAR(1) = cnt_rkn\n"
            "                IWORK(17) = nf_rkn\n"
            "                IWORK(18) = ns_rkn\n"
            "                IWORK(19) = na_rkn\n"
            "                IWORK(20) = nr_rkn\n"
            "                WORK(7) = hlast_rkn\n"
            "            end block"
        )
        src = orig_orb.replace(old_call, new_call, 1)
        Path(f"{RB2}/orblib_{tag}_m.f90").write_text(src)
        _run_timed(["gfortran", *FFLAGS, "-c", f"orblib_{tag}_m.f90"], cwd=RB2)
        _run_timed(
            ["gfortran", *FFLAGS, "-o", f"{RB2}/orblib_{tag}", *mge_paths,
             f"{RB2}/dprkn_integrators_v2.o", f"{RB2}/orblib_{tag}_m.o", f"{LF}/orblibprogram.f90"],
            cwd=RB2,
        )
    print("Built orblib_dprkn8_hoist and orblib_dprkn8_pi cleanly.", flush=True)


def _parse_stats(out: str):
    retries = out.count("Increasing integrator accuracy")
    failed = out.count("failed. Energy conserved up to")
    m = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", out)
    if m:
        calls, nfcn, nstep, naccpt, nrejct = [int(m.group(i)) for i in range(1, 6)]
    else:
        calls = nfcn = nstep = naccpt = nrejct = -1
    return {"calls": calls, "nfcn": nfcn, "nstep": nstep, "naccpt": naccpt, "nrejct": nrejct, "retries": retries, "failed": failed}


def run_bench():
    build_v2()
    infil_src = f"{M00_DIR}/infil"
    cand_in = next(
        Path(f"{infil_src}/{fn}").read_text()
        for fn in sorted(os.listdir(infil_src))
        if fn.startswith("orblib") and fn.endswith(".in")
    )
    lines_tpl = cand_in.strip().splitlines()
    idx_begin = next(i for i, l in enumerate(lines_tpl) if "begin" in l and ".dat" in l)

    run_base = f"{RB2}/run_work"
    os.makedirs(f"{run_base}/datfil", exist_ok=True)
    if not os.path.exists(f"{run_base}/infil"):
        os.symlink(infil_src, f"{run_base}/infil")
    for fn in ("begin.dat", "beginbox.dat"):
        dst_f = f"{run_base}/datfil/{fn}"
        if not os.path.exists(dst_f):
            os.symlink(f"{M00_DIR}/datfil/{fn}", dst_f)

    bins = [
        ("base_dop853",  f"{LF}/orblib_new_mirror"),
        ("dprkn8_v1",    f"{RB1}/orblib_dprkn8"),
        ("dprkn8_hoist", f"{RB2}/orblib_dprkn8_hoist"),
        ("dprkn8_pi",    f"{RB2}/orblib_dprkn8_pi"),
    ]
    cases = [
        ("inner_tube_200", "datfil/begin.dat",    1,    200),
        ("inner_box_200",  "datfil/beginbox.dat", 1,    200),
        ("mid_box_200",    "datfil/beginbox.dat", 5000, 200),
    ]

    all_res = {}
    for cname, bfile, start_i, num_i in cases:
        print(f"\n=== CASE: {cname} ({bfile}, start={start_i}, n={num_i} bundles = {num_i*27} dithers) ===", flush=True)
        case_res = {}
        v1_qgrid = None
        for bname, exe in bins:
            lines = list(lines_tpl)
            lines[idx_begin] = bfile
            lines[idx_begin + 3] = str(start_i)
            lines[idx_begin + 4] = str(num_i)
            tag = f"{cname}_{bname}"
            for k in range(idx_begin + 6, len(lines)):
                if "orblib_qgrid.dat" in lines[k]:
                    lines[k] = f'"datfil/{tag}_qgrid.dat"'
                elif "orblib_losvd_hist.dat" in lines[k]:
                    lines[k] = f'"datfil/{tag}_losvd_hist.dat"'
                elif "orblib_pm_hist.dat" in lines[k]:
                    lines[k] = f'"datfil/{tag}_pm_hist.dat"'
                elif "orbclass.out" in lines[k]:
                    lines[k] = f'"datfil/{tag}_orbclass.out"'
            stdin_txt = "\n".join(lines) + "\n"
            for fn in os.listdir(f"{run_base}/datfil"):
                if fn.startswith(tag):
                    os.remove(f"{run_base}/datfil/{fn}")

            env = os.environ.copy()
            env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
            wall, cpu, out = _run_timed([exe], cwd=run_base, stdin_text=stdin_txt, env=env)
            st = _parse_stats(out)
            st["wall_s"] = wall
            st["cpu_s"] = cpu
            base_cpu = case_res["base_dop853"]["cpu_s"] if "base_dop853" in case_res else cpu
            st["cpu_speedup"] = base_cpu / cpu
            rej_pct = 100.0 * st["nrejct"] / max(st["nstep"], 1)
            st["rej_pct"] = rej_pct

            qg_path = f"{run_base}/datfil/{tag}_qgrid.dat"
            qg_bytes = Path(qg_path).read_bytes() if os.path.exists(qg_path) else b""
            if bname == "dprkn8_v1":
                v1_qgrid = qg_bytes
                eq_note = "V1_REF"
            elif bname == "dprkn8_hoist":
                eq_note = "BIT-EQ_V1" if qg_bytes == v1_qgrid else "NEAR-EQ_V1 (FMA/Hoist)"
            else:
                eq_note = ""
            st["eq_note"] = eq_note
            case_res[bname] = st
            print(
                f"  {bname:14s}: cpu={cpu:6.2f}s ({st['cpu_speedup']:.2f}x) wall={wall:6.2f}s | "
                f"nfcn={st['nfcn']:10d} | nstep={st['nstep']:8d} (rej={rej_pct:4.1f}%) | "
                f"ret={st['retries']:3d} fail={st['failed']} {eq_note}",
                flush=True,
            )
            # Clean output files immediately to keep disk usage ~0
            for fn in os.listdir(f"{run_base}/datfil"):
                if fn.startswith(tag):
                    os.remove(f"{run_base}/datfil/{fn}")
        all_res[cname] = case_res

    with open(f"{RB2}/tier1b_v2_results.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved {RB2}/tier1b_v2_results.json", flush=True)


if __name__ == "__main__":
    run_bench()
