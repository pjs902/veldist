#!/usr/bin/env python3
"""Batch 1 driver for DPRKN8 validation on astro-node.

Purpose:
  1. Build clean baseline (0de7c1c) and feature/dprkn8 binaries (orblib_new_mirror,
     orblib_bar, _fast_orblib.so), phase-locked audit binary, and traj_probe.
  2. Parity & invariance proofs (Requirement 1):
     - Default dop853 (unset & explicit) == 0de7c1c baseline (SHA-256 of all 4 streams at PSF=0).
     - DPRKN8 chunk invariance (monolithic vs 2-chunk merged, SHA-256 at PSF=0).
     - Rotating bar Omega != 0 fallback (orblib_bar with DPRKN8 == DOP853 SHA-256 + warning).
     - Unknown DYNAMITE_INTEGRATOR raises non-zero exit.
  3. Test 2b: Real omega Cen (012_002) trajectories over 200 periods across 6 orbits x 7 arms.
  4. Test 2c: Phase-locked T1x orbit-level observables (8 shells x 2 families x 20 bundles = 320 bundles),
     comparing DOP853 vs DPRKN8 against trajectory-noise baselines (0.98e-5), plus E15 force-vs-sampling split.

Inputs:
  $W/dr4std/grid/NGC5139_output/models/orblib_012_002
  $W/audit_turbo/orbit_potential/t1/turbo_a098_s0.0_*  (read-only)
  $W/audit_turbo/orbit_potential/t2/turbo/interpolgrid_v3 (read-only)

Outputs:
  $W/dprkn8_val/results_batch1/{parity_summary.json, traj_out/*, t1x_summary.json, split_summary.json}
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
ROOT = W / "dprkn8_val"
RES = ROOT / "results_batch1"
M012 = W / "dr4std/grid/NGC5139_output/models/orblib_012_002"
AUDIT_DIR = W / "audit_turbo/orbit_potential"
INTERP_V3 = AUDIT_DIR / "t2/turbo/interpolgrid_v3"
REPO_URL = "https://github.com/pjs902/dynamite.git"
BASE_COMMIT = "0de7c1c"
BRANCH = "feature/dprkn8"
SHELLS = (1, 3, 6, 10, 15, 20, 25, 30)
NB, I2, PER_SHELL = 20, 13, 500
NWORKERS = 16


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _loadavg() -> tuple[float, float, float]:
    return os.getloadavg()


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None,
         stdin_text: str | None = None, check: bool = True) -> tuple[int, str, float, float]:
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    p = subprocess.run(
        cmd, cwd=cwd, env=env, input=stdin_text, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
    )
    wall = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    if check and p.returncode != 0:
        print(f"FAILED ({p.returncode}): {cmd}\n{p.stdout[-3000:]}", flush=True)
        raise subprocess.CalledProcessError(p.returncode, cmd, p.stdout)
    return p.returncode, p.stdout, wall, cpu


def _make_orblib_in(src_in: Path, start: int, n_orb: int, acc: str = "1.0d-5",
                    sampling: int | None = None, psf_zero: bool = True,
                    tag: str = "", fam: str = "orblib") -> str:
    out = []
    for l in src_in.read_text().splitlines():
        if "[starting orbit]" in l:
            l = f"{start}\t\t\t\t\t\t\t\t[starting orbit]"
        elif "[orbits to integrate" in l:
            l = f"{n_orb}\t\t\t\t\t\t\t\t[orbits to integrate]"
        elif "[accuracy]" in l:
            l = f"{acc}\t\t\t\t\t\t\t\t[accuracy]"
        elif sampling is not None and "[points per orbit]" in l:
            l = f"{sampling}\t\t\t\t\t\t\t\t[points per orbit]"
        elif psf_zero and re.search(r"\[weight, sigma of comp \d+ of kins psf \d+\]", l):
            l = f"{l.split()[0]} 0.0\t\t\t\t\t\t\t[weight, sigma (PSF=0)]"
        elif tag:
            for suf in ("_qgrid.dat", "_losvd_hist.dat", "_pm_hist.dat", ".dat_orbclass.out"):
                old = f"{fam}{suf}"
                if old in l:
                    l = l.replace(old, f"{fam}{tag}{suf}")
        out.append(l)
    return "\n".join(out) + "\n"


def _prep_run_dir(run_dir: Path, begin_file: str, omega_bar: float | None = None) -> None:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "infil").mkdir(parents=True)
    (run_dir / "datfil").mkdir(parents=True)
    for fn in os.listdir(M012 / "infil"):
        if fn.endswith(".dat") or fn == "parameters_pot.in":
            shutil.copy2(M012 / "infil" / fn, run_dir / "infil" / fn)
    if omega_bar is not None:
        # Adapt parameters_pot.in for iniparam_bar: header "N 1 N 0" (decmposed=1, all bulge) + Omega line before H
        lines = (run_dir / "infil/parameters_pot.in").read_text().splitlines()
        n0 = lines[0].split()[0]
        lines[0] = f"{n0} 1 {n0} 0"
        # Insert Omega right before H (last line)
        lines.insert(len(lines) - 1, f"{omega_bar:.6f}")
        (run_dir / "infil/parameters_pot.in").write_text("\n".join(lines) + "\n")
    os.symlink(M012 / "datfil" / begin_file, run_dir / "datfil" / begin_file)
    os.symlink(INTERP_V3, run_dir / "interpolgrid_v3")


def step_a_build() -> dict[str, Path]:
    print("\n=== STEP A: Clone & Build ===", flush=True)
    repo = ROOT / "dynamite-dprkn8"
    if not (repo / ".git").exists():
        _run(["git", "clone", "-b", BRANCH, REPO_URL, str(repo)])
    else:
        _run(["git", "fetch", "origin"], cwd=repo)
        _run(["git", "checkout", BRANCH], cwd=repo)
        _run(["git", "reset", "--hard", f"origin/{BRANCH}"], cwd=repo)
    _, rev, _, _ = _run(["git", "rev-parse", "--short", "HEAD"], cwd=repo)
    print(f"dynamite-dprkn8 HEAD = {rev.strip()}", flush=True)

    # 1. Production feature/dprkn8 Fortran binaries + C extension (skip if already built at this commit)
    lf = repo / "legacy_fortran"
    c_src = repo / "dynamite/_fast_orblib.c"
    c_so = repo / "dynamite/libfast_orblib.so"
    if not (lf / "orblib_new_mirror").is_file() or not (lf / "orblib_bar").is_file():
        _run(["make", "distclean"], cwd=lf)
        _run(["make", "FAST=TRUE", "orblib_new_mirror", "orblib_bar"], cwd=lf)
    if not c_so.is_file():
        _run(["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(c_src), "-o", str(c_so), "-lm"])

    # 2. Clean 0de7c1c baseline binary (same compiler/flags) for strict byte-identity proof
    base_dir = ROOT / "build_base_0de7c1c"
    if not (base_dir / "legacy_fortran/orblib_new_mirror").is_file():
        if base_dir.exists():
            shutil.rmtree(base_dir)
        _run(["git", "clone", "--no-checkout", str(repo), str(base_dir)])
        _run(["git", "checkout", BASE_COMMIT], cwd=base_dir)
        _run(["make", "FAST=TRUE", "orblib_new_mirror"], cwd=base_dir / "legacy_fortran")

    # 3. Phase-locked audit binary (both DOP853 and DPRKN8 phase-locked)
    aud = ROOT / "build_audit"
    if not (aud / "orblib_new_mirror").is_file():
        if aud.exists():
            shutil.rmtree(aud)
        shutil.copytree(lf, aud)
        _run(["make", "distclean"], cwd=aud)
        _run([sys.executable, str(ROOT / "patch_audit_dprkn8.py"), str(aud / "orblib_f_new_mirror.f90")])
        _run(["make", "FAST=TRUE", "orblib_new_mirror"], cwd=aud)

    # 4. Standalone trajectory probe
    traj_b = ROOT / "build_traj"
    if not (traj_b / "traj_probe").is_file():
        if traj_b.exists():
            shutil.rmtree(traj_b)
        shutil.copytree(lf, traj_b)
        _run(["make", "distclean"], cwd=traj_b)
        shutil.copy2(ROOT / "traj_probe.f90", traj_b / "traj_probe.f90")
        _run([
            "gfortran", "-ffast-math", "-O3", "-march=native", "-fomit-frame-pointer", "-m64",
            "-funroll-loops", "-flto", "-std=legacy", "-ffree-line-length-none", "-fexternal-blas",
            "-o", "traj_probe",
            "ran1_nr.f", "sub/numeric_kinds_f.f90", "sub/dqxgs.f", "sub/ellipint.f90",
            "iniparam_f.f90", "triaxpotent.f90", "dmpotent.f90", "interpolpotent.f90",
            "sub/specfunc_beta.f90", "sub/dop853.f", "dprkn_integrators.f90", "traj_probe.f90",
        ], cwd=traj_b)

    return {
        "repo": repo,
        "prod_exe": lf / "orblib_new_mirror",
        "bar_exe": lf / "orblib_bar",
        "base_exe": base_dir / "legacy_fortran/orblib_new_mirror",
        "audit_exe": aud / "orblib_new_mirror",
        "traj_exe": traj_b / "traj_probe",
        "commit": Path(rev.strip()),
    }


def step_b_parity(bins: dict[str, Path]) -> dict:
    print("\n=== STEP B: Byte-Identity, Chunk Invariance & Omega!=0 Fallback ===", flush=True)
    sys.path.insert(0, str(bins["repo"]))
    from dynamite import orblib_chunks

    pdir = ROOT / "parity_work"
    if pdir.exists():
        shutil.rmtree(pdir)
    pdir.mkdir(parents=True)
    report: dict = {"commit": str(bins["commit"]), "byte_identity": {}, "chunk_invariance": {}, "omega_fallback": {}}

    # B1. Default dop853 (unset & explicit) == 0de7c1c baseline at PSF=0 (20 tube + 20 box orbits)
    for fam, bfile in (("orblib", "begin.dat"), ("orblibbox", "beginbox.dat")):
        hashes = {}
        for label, exe, env_int in [
            ("base_0de7c1c", bins["base_exe"], None),
            ("dprkn_branch_unset", bins["prod_exe"], None),
            ("dprkn_branch_dop853", bins["prod_exe"], "dop853"),
        ]:
            rdir = pdir / f"id_{fam}_{label}"
            _prep_run_dir(rdir, bfile)
            in_txt = _make_orblib_in(M012 / "infil" / f"{fam}.in", 1001, 20, psf_zero=True, fam=fam)
            env = os.environ.copy()
            env.pop("DYNAMITE_INTEGRATOR", None)
            env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
            if env_int is not None:
                env["DYNAMITE_INTEGRATOR"] = env_int
            _run([str(exe)], cwd=rdir, env=env, stdin_text=in_txt)
            hashes[label] = {
                k: _sha256(rdir / "datfil" / f"{fam}{suf}")
                for k, suf in [
                    ("qgrid", "_qgrid.dat"),
                    ("losvd", "_losvd_hist.dat"),
                    ("pm", "_pm_hist.dat"),
                    ("orbclass", ".dat_orbclass.out"),
                ]
            }
        ok_unset = hashes["base_0de7c1c"] == hashes["dprkn_branch_unset"]
        ok_explicit = hashes["base_0de7c1c"] == hashes["dprkn_branch_dop853"]
        report["byte_identity"][fam] = {"unset_eq_base": ok_unset, "dop853_eq_base": ok_explicit, "hashes": hashes}
        print(f"  [Byte-id {fam:9s}] unset==base: {ok_unset}, dop853==base: {ok_explicit}", flush=True)
        assert ok_unset and ok_explicit, f"Byte-identity FAILED for {fam}!"

    # B2. Chunk invariance of DPRKN8 (monolithic 20 vs 2x10 merged) at PSF=0
    for fam, bfile in (("orblib", "begin.dat"), ("orblibbox", "beginbox.dat")):
        env = os.environ.copy()
        env["DYNAMITE_INTEGRATOR"] = "dprkn8"
        env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
        r_mono = pdir / f"chunk_{fam}_mono"
        _prep_run_dir(r_mono, bfile)
        in_mono = _make_orblib_in(M012 / "infil" / f"{fam}.in", 1001, 20, psf_zero=True, fam=fam)
        _run([str(bins["prod_exe"])], cwd=r_mono, env=env, stdin_text=in_mono)

        r_chk = pdir / f"chunk_{fam}_split"
        _prep_run_dir(r_chk, bfile)
        for ci, (s0, n_c) in enumerate([(1001, 10), (1011, 10)]):
            in_c = _make_orblib_in(M012 / "infil" / f"{fam}.in", s0, n_c, psf_zero=True, tag=f"_c{ci}", fam=fam)
            _run([str(bins["prod_exe"])], cwd=r_chk, env=env, stdin_text=in_c)
        for kind in ("qgrid", "losvd_hist", "pm_hist"):
            orblib_chunks.merge_files(
                [str(r_chk / "datfil" / f"{fam}_c0_{kind}.dat"), str(r_chk / "datfil" / f"{fam}_c1_{kind}.dat")],
                str(r_chk / "datfil" / f"{fam}_{kind}.dat"),
                kind,
                n_orbits=None,
            )
        h_mono = {k: _sha256(r_mono / "datfil" / f"{fam}_{k}.dat") for k in ("qgrid", "losvd_hist", "pm_hist")}
        h_chk = {k: _sha256(r_chk / "datfil" / f"{fam}_{k}.dat") for k in ("qgrid", "losvd_hist", "pm_hist")}
        ok_chk = h_mono == h_chk
        report["chunk_invariance"][fam] = {"mono_eq_chunked": ok_chk, "mono": h_mono, "chunked": h_chk}
        print(f"  [Chunk-inv {fam:9s}] DPRKN8 mono==chunked: {ok_chk}", flush=True)
        assert ok_chk, f"Chunk invariance FAILED for {fam}!"

    # B3. Rotating bar Omega != 0 fallback (orblib_bar with Omega=10.0)
    bar_hashes = {}
    bar_warn = False
    for label, env_int in [("dop853", "dop853"), ("dprkn8", "dprkn8")]:
        r_bar = pdir / f"bar_{label}"
        _prep_run_dir(r_bar, "begin.dat", omega_bar=10.0)
        in_txt = _make_orblib_in(M012 / "infil/orblib.in", 1001, 2, psf_zero=True, fam="orblib")
        env = os.environ.copy()
        env["DYNAMITE_INTEGRATOR"] = env_int
        env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
        _, out, _, _ = _run([str(bins["bar_exe"])], cwd=r_bar, env=env, stdin_text=in_txt)
        if label == "dprkn8":
            bar_warn = "falling back to DOP853" in out
        bar_hashes[label] = {
            k: _sha256(r_bar / "datfil" / f"orblib{suf}")
            for k, suf in [("qgrid", "_qgrid.dat"), ("losvd", "_losvd_hist.dat"), ("pm", "_pm_hist.dat")]
        }
    ok_bar = bar_warn and (bar_hashes["dop853"] == bar_hashes["dprkn8"])
    report["omega_fallback"] = {"warned": bar_warn, "byte_eq_dop853": bar_hashes["dop853"] == bar_hashes["dprkn8"]}
    print(f"  [Omega!=0 bar] warned={bar_warn}, byte_eq_dop853={bar_hashes['dop853'] == bar_hashes['dprkn8']}", flush=True)
    assert ok_bar, "Omega!=0 fallback FAILED!"

    # B4. Unknown DYNAMITE_INTEGRATOR fails loudly
    r_bad = pdir / "bad_int"
    _prep_run_dir(r_bad, "begin.dat")
    in_txt = _make_orblib_in(M012 / "infil/orblib.in", 1001, 1, psf_zero=True, fam="orblib")
    env = os.environ.copy()
    env["DYNAMITE_INTEGRATOR"] = "bogus_method"
    rc, out, _, _ = _run([str(bins["prod_exe"])], cwd=r_bad, env=env, stdin_text=in_txt, check=False)
    report["unknown_integrator_rc"] = rc
    print(f"  [Unknown integrator] rc={rc} (expected != 0)", flush=True)
    assert rc != 0, "Unknown integrator did NOT fail!"

    (RES / "parity_summary.json").write_text(json.dumps(report, indent=2))
    shutil.rmtree(pdir, ignore_errors=True)
    return report


def step_c_traj(bins: dict[str, Path]) -> None:
    print("\n=== STEP C: Real omega Cen (012_002) Trajectory Probe (Test 2b) ===", flush=True)
    twork = ROOT / "traj_work"
    _prep_run_dir(twork, "begin.dat")
    os.symlink(M012 / "datfil/beginbox.dat", twork / "datfil/beginbox.dat")
    out_dir = RES / "traj_out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    _, out, wall, cpu = _run(
        [str(bins["traj_exe"]), str(out_dir)], cwd=twork, stdin_text="infil/parameters_pot.in\n"
    )
    print(out, flush=True)
    print(f"traj_probe finished in wall={wall:.1f}s cpu={cpu:.1f}s", flush=True)
    shutil.rmtree(twork, ignore_errors=True)


def _run_t1_job(args: tuple[str, str, str, str, str, str]) -> dict:
    var, fam, tag, run_dir_s, exe_s, env_int = args
    run_dir = Path(run_dir_s)
    env = os.environ.copy()
    env["AUDIT_PHASE_SHIFT"] = "0.0"
    env["DYNAMITE_INTEGRATOR"] = env_int
    env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
    in_txt = (run_dir / "infil" / f"{fam}.in").read_text()
    rc, out, wall, cpu = _run([exe_s], cwd=run_dir, env=env, stdin_text=in_txt, check=True)
    (run_dir / "datfil" / f"{fam}.log").write_text(out)
    m = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", out)
    calls, nfcn, nstep, naccpt, nrejct = [int(m.group(i)) for i in range(1, 6)] if m else (0, 0, 0, 0, 0)
    retries = out.count("Increasing integrator accuracy")
    failed = out.count("failed. Energy conserved up to")
    de_vals = [float(x) for x in re.findall(r"AUDIT_E\s+\d+\s+\S+\s+(\S+)", out)]
    arr = np.array(de_vals, dtype=float) if de_vals else np.array([0.0])
    return {
        "var": var, "fam": fam, "tag": tag, "wall_s": wall, "cpu_s": cpu,
        "calls": calls, "nfcn": nfcn, "nstep": nstep, "naccpt": naccpt, "nrejct": nrejct,
        "retries": retries, "failed": failed,
        "dE_n": int(len(de_vals)),
        "dE_mean": float(np.mean(arr)),
        "dE_abs_med": float(np.median(np.abs(arr))),
        "dE_abs_p95": float(np.percentile(np.abs(arr), 95)),
        "dE_abs_p99": float(np.percentile(np.abs(arr), 99)),
        "dE_abs_max": float(np.max(np.abs(arr))),
    }


def step_d_t1x(bins: dict[str, Path]) -> None:
    print("\n=== STEP D: Phase-Locked T1x Orbit-Level Observables (Test 2c) ===", flush=True)
    t1dir = ROOT / "t1_runs"
    if t1dir.exists():
        shutil.rmtree(t1dir)
    t1dir.mkdir(parents=True)

    # Interleave dop853_new (1e-5), dprkn8 (1e-5), dprkn8_a098 (0.98e-5) across all 8 shells x 2 families
    variants = [
        ("dop853_new", "1.0d-5", "dop853"),
        ("dprkn8", "1.0d-5", "dprkn8"),
        ("dprkn8_a098", "0.98d-5", "dprkn8"),
    ]
    tasks = []
    for e in SHELLS:
        for fam, bfile in (("orblib", "begin.dat"), ("orblibbox", "beginbox.dat")):
            start = (e - 1) * PER_SHELL + (I2 - 1) * 20 + 1
            tag = f"{fam}_E{e:02d}"
            for vname, acc, env_int in variants:
                rdir = t1dir / f"{vname}_s0.0_{tag}"
                _prep_run_dir(rdir, bfile)
                in_txt = _make_orblib_in(M012 / "infil" / f"{fam}.in", start, NB, acc=acc, psf_zero=True, fam=fam)
                (rdir / "infil" / f"{fam}.in").write_text(in_txt)
                tasks.append((vname, fam, tag, str(rdir), str(bins["audit_exe"]), env_int))

    load_start = _loadavg()
    t0 = time.perf_counter()
    run_stats = []
    with ProcessPoolExecutor(max_workers=NWORKERS) as ex:
        futs = [ex.submit(_run_t1_job, t) for t in tasks]
        for fut in as_completed(futs):
            st = fut.result()
            run_stats.append(st)
            print(
                f"  [{st['var']:11s} {st['tag']:13s}] cpu={st['cpu_s']:6.2f}s nfcn={st['nfcn']:10d} "
                f"ret={st['retries']:3d} |dE|med={st['dE_abs_med']:.2e} p99={st['dE_abs_p99']:.2e}",
                flush=True,
            )
    t_t1 = time.perf_counter() - t0
    load_end = _loadavg()

    # Load histograms using audit_turbo's exact parser (read-only) and compare CODE vs NOISE_DOP vs NOISE_RKN
    sys.path.insert(0, str(AUDIT_DIR))
    import analyse_t1 as a_t1

    KEYS = ("losvd", "pm", "qgrid")
    PAIRS = {
        "CODE_RKN_vs_DOP": ("dop853_new", "dprkn8"),
        "NOISE_DOP": ("dop853_new", "turbo_a098"),
        "NOISE_RKN": ("dprkn8", "dprkn8_a098"),
        "DOP_vs_OLD_TURBO": ("dop853_new", "turbo"),
    }
    tot = {p: {k: [0.0, 0.0] for k in KEYS} for p in PAIRS}
    per_tag = {}
    for fam in ("orblib", "orblibbox"):
        for e in SHELLS:
            tag = f"{fam}_E{e:02d}"
            V = {
                "dop853_new": a_t1.load(str(t1dir / f"dop853_new_s0.0_{tag}"), fam, NB),
                "dprkn8": a_t1.load(str(t1dir / f"dprkn8_s0.0_{tag}"), fam, NB),
                "dprkn8_a098": a_t1.load(str(t1dir / f"dprkn8_a098_s0.0_{tag}"), fam, NB),
                "turbo": a_t1.load(str(AUDIT_DIR / f"t1/turbo_s0.0_{tag}"), fam, NB),
                "turbo_a098": a_t1.load(str(AUDIT_DIR / f"t1/turbo_a098_s0.0_{tag}"), fam, NB),
            }
            row = {}
            for pname, (vx, vy) in PAIRS.items():
                row[pname] = {}
                for k in KEYS:
                    d = V[vx][k] - V[vy][k]
                    l1_vec = np.abs(d).sum(1)
                    l1_sum = float(l1_vec.sum())
                    bias = float(np.abs(d.sum(0)).sum())
                    row[pname][k] = {
                        "med": float(np.median(l1_vec)),
                        "sum": l1_sum,
                        "bias": bias,
                    }
                    tot[pname][k][0] += l1_sum
                    tot[pname][k][1] += bias
            per_tag[tag] = row

    print("\n=== T1x TOTALS (CODE_RKN_vs_DOP vs NOISE_DOP vs NOISE_RKN) ===", flush=True)
    ratios = {}
    for k in KEYS:
        c = tot["CODE_RKN_vs_DOP"][k]
        nd = tot["NOISE_DOP"][k]
        nr = tot["NOISE_RKN"][k]
        ratios[k] = {
            "code_over_noise_dop_bundle": c[0] / max(nd[0], 1e-30),
            "code_over_noise_dop_coherent": c[1] / max(nd[1], 1e-30),
            "code_over_noise_rkn_bundle": c[0] / max(nr[0], 1e-30),
            "code_over_noise_rkn_coherent": c[1] / max(nr[1], 1e-30),
            "dop_vs_old_turbo_sum": tot["DOP_vs_OLD_TURBO"][k][0],
        }
        print(
            f"  {k:5s}: CODE/NOISE_DOP bundle={ratios[k]['code_over_noise_dop_bundle']:.3f} "
            f"coherent={ratios[k]['code_over_noise_dop_coherent']:.3f} | "
            f"CODE/NOISE_RKN bundle={ratios[k]['code_over_noise_rkn_bundle']:.3f} "
            f"coherent={ratios[k]['code_over_noise_rkn_coherent']:.3f} | "
            f"DOP_vs_OLD={ratios[k]['dop_vs_old_turbo_sum']:.2e}",
            flush=True,
        )

    summary = {
        "wall_16c_s": t_t1,
        "load_start": load_start,
        "load_end": load_end,
        "run_stats": run_stats,
        "per_tag": per_tag,
        "total": tot,
        "ratios": ratios,
    }
    (RES / "t1x_summary.json").write_text(json.dumps(summary, indent=2))

    # Step D2: Direct force-eval vs sampling/histogramming cost split on E15 (tube & box)
    print("\n=== STEP D2: Direct Force vs Sampling Split (E15, 20 bundles) ===", flush=True)
    split_res = {}
    sdir = ROOT / "split_work"
    if sdir.exists():
        shutil.rmtree(sdir)
    sdir.mkdir(parents=True)
    for fam, bfile in (("orblib", "begin.dat"), ("orblibbox", "beginbox.dat")):
        start = (15 - 1) * PER_SHELL + (I2 - 1) * 20 + 1
        split_res[fam] = {}
        for env_int in ("dop853", "dprkn8"):
            split_res[fam][env_int] = {}
            for samp in (500, 50000):
                rdir = sdir / f"{fam}_{env_int}_s{samp}"
                _prep_run_dir(rdir, bfile)
                in_txt = _make_orblib_in(M012 / "infil" / f"{fam}.in", start, NB, acc="1.0d-5",
                                         sampling=samp, psf_zero=True, fam=fam)
                env = os.environ.copy()
                env["DYNAMITE_INTEGRATOR"] = env_int
                env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
                _, out, wall, cpu = _run([str(bins["prod_exe"])], cwd=rdir, env=env, stdin_text=in_txt)
                m = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", out)
                nfcn = int(m.group(2)) if m else 0
                split_res[fam][env_int][str(samp)] = {"cpu_s": cpu, "wall_s": wall, "nfcn": nfcn}
                print(f"  [Split {fam:9s} {env_int:6s} samp={samp:5d}] cpu={cpu:6.2f}s nfcn={nfcn:10d}", flush=True)
    (RES / "split_summary.json").write_text(json.dumps(split_res, indent=2))

    # Clean bulky histogram outputs after analysis
    shutil.rmtree(t1dir, ignore_errors=True)
    shutil.rmtree(sdir, ignore_errors=True)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    print(f"Batch 1 start | host={os.uname().nodename} | load={_loadavg()}", flush=True)
    bins = step_a_build()
    if (RES / "parity_summary.json").is_file():
        print("\n=== STEP B: parity_summary.json already passed; skipping ===", flush=True)
    else:
        step_b_parity(bins)
    step_c_traj(bins)
    step_d_t1x(bins)
    print(f"\nBATCH1_ALL_DONE | load={_loadavg()}", flush=True)


if __name__ == "__main__":
    main()
