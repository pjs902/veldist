#!/usr/bin/env python3
"""Tier 1B Integrator Prototype Benchmark on real run12_v3_clean m00 orbits.

Builds 4 isolated real orblib_new_mirror executables in $W/turbo-v4-proto/rkn_bench/
(zero edits to $W/dynamite-turbo):
  1. orblib_base   : exact production DOP853 (IOUT=2, 15 force evals/step)
  2. orblib_lazy   : DOP853 with 6-line Lazy-Dense IOUT=3 (skips K14..K16 when
                     X+H < XOUT -> 100% bit-for-bit identical trajectories!)
  3. orblib_dprkn6 : Dormand & Prince (1987) DPRKN6FM 6(4) FSAL (5 evals/step +
                     quintic Hermite dense output at 0 extra force evals)
  4. orblib_dprkn8 : Dormand, El-Mikkawy & Prince (1987) DPRKN8 8(6) FSAL
                     (8 evals/step + quintic Hermite dense output at 0 extra evals)

Runs all 4 on real m00 chunks (inner plunging boxes, mid boxes, inner tubes),
measuring wall time, force evaluations, retries, failures, and exact output
comparison of qgrid + losvd_hist files.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
LF = f"{W}/dynamite-turbo/legacy_fortran"
PROTO = f"{W}/turbo-v4-proto"
RB = f"{PROTO}/rkn_bench"
M00_DIR = f"{PROTO}/m00_bench/NGC5139_output/models/orblib_000_000"

MGE_OBJS = [
    "ran1_nr.o", "numeric_kinds_f.o", "dqxgs.o", "iniparam_f.o",
    "triaxpotent.o", "dmpotent.o", "interpolpotent.o", "ellipint.o",
    "specfunc_beta.o",
]
FFLAGS = ["-O3", "-march=native", "-ffast-math", f"-I{RB}", f"-I{LF}"]


def _run(cmd, cwd=None, stdin_text=None):
    t0 = time.perf_counter()
    p = subprocess.run(
        cmd, cwd=cwd, input=stdin_text, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if p.returncode != 0:
        print(f"CMD FAILED ({p.returncode}): {cmd}\n{p.stdout}", flush=True)
        p.check_returncode()
    return time.perf_counter() - t0, p.stdout


def build_executables():
    os.makedirs(RB, exist_ok=True)
    # 1. Compile dprkn_integrators.f90 + numrec_arloc.f90
    shutil.copy2(f"{PROTO}/dprkn_integrators.f90", f"{RB}/dprkn_integrators.f90")
    _run(["gfortran", *FFLAGS, "-c", "dprkn_integrators.f90"], cwd=RB)
    _run(["gfortran", *FFLAGS, "-w", "-c", f"{LF}/sub/numrec_arloc.f", "-o", f"{RB}/numrec_arloc.o"], cwd=RB)

    # 2. Build lazy-dense dop853_lazy.f (IOUT == 3 skips dense stages if XPH < RPAR(1))
    dop_src = Path(f"{LF}/sub/dop853.f").read_text()
    # Patch lines: IF (IOUT.GE.2) THEN -> IF (IOUT.EQ.2 .OR. (IOUT.EQ.3 .AND. XPH.GE.RPAR(1))) THEN
    # And skip SOLOUT call if IOUT.EQ.3 .AND. X.LT.RPAR(1)
    assert "IF (IOUT.GE.2) THEN" in dop_src
    dop_lazy = dop_src.replace(
        "         IF (IOUT.GE.2) THEN",
        "         IF (IOUT.EQ.2 .OR. (IOUT.EQ.3 .AND. XPH.GE.RPAR(1))) THEN",
        1,
    )
    dop_lazy = dop_lazy.replace(
        "         IF (IOUT.GE.1) THEN\n            CALL SOLOUT(NACCPT+1,XOLD,X,Y,N,CONT,ICOMP,NRD,",
        "         IF (IOUT.EQ.1 .OR. IOUT.EQ.2 .OR. (IOUT.EQ.3 .AND. X.GE.RPAR(1))) THEN\n            CALL SOLOUT(NACCPT+1,XOLD,X,Y,N,CONT,ICOMP,NRD,",
        1,
    )
    Path(f"{RB}/dop853_lazy.f").write_text(dop_lazy)
    _run(["gfortran", *FFLAGS, "-ffixed-line-length-none", "-w", "-c", "dop853_lazy.f"], cwd=RB)

    # 3. Copy orblibprogram.f90 and build 3 variants of orblib_f_new_mirror.f90
    orig_orb = Path(f"{LF}/orblib_f_new_mirror.f90").read_text()

    # 3a. Lazy-dense variant: IOUT = 3, SOLOUT sets RPAR(1) = XOUT
    orb_lazy = orig_orb.replace("IOUT = 2", "IOUT = 3", 1)
    orb_lazy = orb_lazy.replace(
        "XOUT = X + step*(1.0_dp + rnd)",
        "XOUT = X + step*(1.0_dp + rnd)\n            RPAR(1) = XOUT",
        1,
    )
    orb_lazy = orb_lazy.replace(
        "            end do\n        END IF\n    END SUBROUTINE SOLOUT",
        "            end do\n            if (count >= integrator_points) then\n                RPAR(1) = 1.0e300_dp\n            else\n                RPAR(1) = XOUT\n            end if\n        END IF\n    END SUBROUTINE SOLOUT",
        1,
    )
    Path(f"{RB}/orblib_lazy_m.f90").write_text(orb_lazy)
    _run(["gfortran", *FFLAGS, "-c", "orblib_lazy_m.f90"], cwd=RB)

    # 3b & 3c. DPRKN6FM and DPRKN8 variants
    for tag, subname in [("dprkn6", "dprkn6_integrate"), ("dprkn8", "dprkn8_integrate")]:
        src = orig_orb
        # Inject `use dprkn_mod` in integrate_orbit subroutine and replace CALL DOP853(...)
        old_call = (
            "            !CALL OF THE SUBROUTINE DOPRI8 ( The dop853 integrator.)\n"
            "            CALL DOP853(N, derivs, X, Y, XEND, RTOL, ATOL, ITOL, SOLOUT, IOUT, &\n"
            "                        WORK, LWORK, IWORK, LIWORK, RPAR, IPAR, IDID)"
        )
        assert old_call in src, f"Could not find DOP853 call for {tag}"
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
        src = src.replace(old_call, new_call, 1)
        Path(f"{RB}/orblib_{tag}_m.f90").write_text(src)
        _run(["gfortran", *FFLAGS, "-c", f"orblib_{tag}_m.f90"], cwd=RB)

    # Link all 3 new binaries (baseline uses production $LF/orblib_new_mirror directly!)
    mge_paths = [f"{LF}/{o}" for o in MGE_OBJS] + [f"{RB}/numrec_arloc.o"]
    _run(["gfortran", *FFLAGS, "-o", f"{RB}/orblib_lazy", *mge_paths, f"{RB}/dop853_lazy.o", f"{RB}/orblib_lazy_m.o", f"{LF}/orblibprogram.f90"], cwd=RB)
    _run(["gfortran", *FFLAGS, "-o", f"{RB}/orblib_dprkn6", *mge_paths, f"{RB}/dop853_lazy.o", f"{RB}/dprkn_integrators.o", f"{RB}/orblib_dprkn6_m.o", f"{LF}/orblibprogram.f90"], cwd=RB)
    _run(["gfortran", *FFLAGS, "-o", f"{RB}/orblib_dprkn8", *mge_paths, f"{RB}/dop853_lazy.o", f"{RB}/dprkn_integrators.o", f"{RB}/orblib_dprkn8_m.o", f"{LF}/orblibprogram.f90"], cwd=RB)
    print("Built all 3 prototype binaries cleanly.", flush=True)


def _find_orblib_in_template():
    # Read real m00 infil/orblib.in or orblibbox.in from dr4grid or generate from m00_bench
    for nm in ("orblibbox.in", "orblib.in"):
        p = f"{M00_DIR}/infil/{nm}"
        if os.path.exists(p):
            return Path(p).read_text()
    # Fallback: read from run12_v3_clean m00
    src = f"{W}/dr4std/inv/turbo_round_test/run12_v3_clean/NGC5139_output/models/orblib_000_000/infil"
    for fn in sorted(os.listdir(src)):
        if "orblib" in fn and fn.endswith(".in"):
            return Path(f"{src}/{fn}").read_text()
    raise FileNotFoundError("No orblib*.in template found")


def _parse_stats(out: str):
    def _grab(pat):
        m = re.search(pat, out)
        return int(m.group(1)) if m else -1
    retries = out.count("Increasing integrator accuracy")
    failed = out.count("failed. Energy conserved up to")
    # Look for Integrator stats line if printed
    m_stat = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", out)
    if m_stat:
        calls, nfcn, nstep, naccpt, nrejct = [int(m_stat.group(i)) for i in range(1, 6)]
    else:
        calls = nfcn = nstep = naccpt = nrejct = -1
    return {"calls": calls, "nfcn": nfcn, "nstep": nstep, "naccpt": naccpt, "nrejct": nrejct, "retries": retries, "failed": failed}


def run_bench():
    build_executables()
    # Inspect real m00 infil to build clean chunk inputs
    infil_src = f"{M00_DIR}/infil"
    print("m00 infil files:", sorted(os.listdir(infil_src))[:20], flush=True)
    # Grab real orblibbox_c0.in or orblib.in from m00 or run12_v3_clean
    cand_in = None
    for fn in sorted(os.listdir(infil_src)):
        if fn.startswith("orblib") and fn.endswith(".in"):
            cand_in = Path(f"{infil_src}/{fn}").read_text()
            print(f"Template ({fn}):\n{cand_in}", flush=True)
            break

    bins = [
        ("base_dop853", f"{LF}/orblib_new_mirror"),
        ("lazy_dop853", f"{RB}/orblib_lazy"),
        ("dprkn8_fsal", f"{RB}/orblib_dprkn8"),
        ("dprkn6_fsal", f"{RB}/orblib_dprkn6"),
    ]
    cases = [
        ("inner_box_600",  "datfil/beginbox.dat", 1,    600),
        ("mid_box_600",    "datfil/beginbox.dat", 5000, 600),
        ("inner_tube_600", "datfil/begin.dat",    1,    600),
    ]

    # Build a clean shared run dir with symlinks to m00's infil & begin*.dat & interpolgrid
    # Find interpolgrid inside m00 if present
    run_base = f"{RB}/run_work"
    os.makedirs(f"{run_base}/datfil", exist_ok=True)
    if not os.path.exists(f"{run_base}/infil"):
        os.symlink(infil_src, f"{run_base}/infil")
    for fn in ("begin.dat", "beginbox.dat"):
        dst_f = f"{run_base}/datfil/{fn}"
        if not os.path.exists(dst_f):
            os.symlink(f"{M00_DIR}/datfil/{fn}", dst_f)

    # Modify template lines for each case & output tag
    lines_tpl = cand_in.strip().splitlines()
    # Standard orblib.in lines:
    # 0: #comment / or 1 (use_interpol) / ... let's detect line indices cleanly
    # Actually print and adapt based on lines matching begin*.dat / numeric lines
    idx_begin = next(i for i, l in enumerate(lines_tpl) if "begin" in l and ".dat" in l)
    # After begin.dat:
    # idx_begin+1: n_orbits (200)
    # idx_begin+2: n_points (50000)
    # idx_begin+3: start_orbit
    # idx_begin+4: n_start
    # idx_begin+5: accuracy (1.0d-5)
    # idx_begin+6: random_seed (4242)
    # idx_begin+7: out_tag
    all_res = {}
    for cname, bfile, start_i, num_i in cases:
        print(f"\n=== CASE: {cname} ({bfile}, start={start_i}, n={num_i} bundles = {num_i*27} dithers) ===", flush=True)
        case_res = {}
        ref_qgrid = None
        ref_losvd = None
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
            # Clean prior outputs for this tag
            for fn in os.listdir(f"{run_base}/datfil"):
                if fn.startswith(tag):
                    os.remove(f"{run_base}/datfil/{fn}")

            env = os.environ.copy()
            env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
            t0 = time.perf_counter()
            p = subprocess.run(
                [exe], cwd=run_base, input=stdin_txt, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, check=True,
            )
            dt = time.perf_counter() - t0
            st = _parse_stats(p.stdout)

            # Compare generated qgrid & losvd_hist bytes/arrays against base_dop853
            qg_path = f"{run_base}/datfil/{tag}_qgrid.dat"
            lv_path = f"{run_base}/datfil/{tag}_losvd_hist.dat"
            qg_bytes = Path(qg_path).read_bytes() if os.path.exists(qg_path) else b""
            lv_bytes = Path(lv_path).read_bytes() if os.path.exists(lv_path) else b""
            if bname == "base_dop853":
                ref_qgrid, ref_losvd = qg_bytes, lv_bytes
                bit_eq = "REF"
            else:
                bit_eq = "BIT-EXACT" if (qg_bytes == ref_qgrid and lv_bytes == ref_losvd and len(qg_bytes) > 0) else "DIFF (expected for RKN)"

            base_dt = case_res["base_dop853"]["wall_s"] if "base_dop853" in case_res else dt
            sp = base_dt / dt
            st["wall_s"] = dt
            st["speedup"] = sp
            st["bit_eq"] = bit_eq
            case_res[bname] = st
            print(
                f"  {bname:14s}: wall={dt:6.2f}s ({sp:.2f}x) | nfcn={st['nfcn']:10d} | "
                f"nstep={st['nstep']:8d} (rej={st['nrejct']:6d}) | retries={st['retries']:4d} fail={st['failed']} | {bit_eq}",
                flush=True,
            )
        all_res[cname] = case_res

    with open(f"{RB}/tier1b_results.json", "w") as f:
        json.dump(all_res, f, indent=2)


if __name__ == "__main__":
    run_bench()
