#!/usr/bin/env python3
"""Finish Batch 1 analysis on the already-completed 48 T1x runs + run E15 force/sampling split.

Reads $W/dprkn8_val/t1_runs/ (already integrated by dprkn8_b1g_n12) and
$W/audit_turbo/orbit_potential/t1/ (read-only), fixes qgrid_light_only decoding
(16,000 light cells vs 256,000 full 16-moment cells), runs the 8-run E15
sampling=500 vs 50000 split (~60 s), writes t1x_summary.json and split_summary.json,
and cleans up t1_runs/.
"""

from __future__ import annotations

import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
ROOT = W / "dprkn8_val"
RES = ROOT / "results_batch1"
M012 = W / "dr4std/grid/NGC5139_output/models/orblib_012_002"
AUDIT_DIR = W / "audit_turbo/orbit_potential"
INTERP_V3 = AUDIT_DIR / "t2/turbo/interpolgrid_v3"
PROD_EXE = ROOT / "dynamite-dprkn8/legacy_fortran/orblib_new_mirror"
SHELLS = (1, 3, 6, 10, 15, 20, 25, 30)
NB, I2, PER_SHELL = 20, 13, 500


def _qgrid_light_safe(path: Path, n_orb: int) -> np.ndarray:
    sys.path.insert(0, str(AUDIT_DIR))
    import analyse_t1 as a_t1

    recs = a_t1.records(str(path))[a_t1.HDR["qgrid"] :]
    if len(recs) != 3 * n_orb:
        raise ValueError(f"{path}: {len(recs)} records, expected {3 * n_orb}")
    out = []
    for j in range(n_orb):
        a = np.frombuffer(max(recs[3 * j : 3 * j + 3], key=len), "<f8")
        # 40*20*20 = 16,000 cells; full qgrid stores 16 moments (256,000), light-only stores 1 (16,000)
        n_ql = 16 if a.size >= 256000 else 1
        out.append(a.reshape((n_ql, -1), order="F")[0])
    return np.array(out)


def _load_safe(run_dir: Path, fam: str, n_orb: int) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(AUDIT_DIR))
    import analyse_t1 as a_t1

    return {
        "losvd": a_t1.dense_hist(str(run_dir / "datfil" / f"{fam}_losvd_hist.dat"), False, n_orb),
        "pm": a_t1.dense_hist(str(run_dir / "datfil" / f"{fam}_pm_hist.dat"), True, n_orb),
        "qgrid": _qgrid_light_safe(run_dir / "datfil" / f"{fam}_qgrid.dat", n_orb),
    }


def _parse_log_stats(var: str, fam: str, tag: str, log_path: Path) -> dict:
    out = log_path.read_text(errors="replace")
    m = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", out)
    calls, nfcn, nstep, naccpt, nrejct = [int(m.group(i)) for i in range(1, 6)] if m else (0, 0, 0, 0, 0)
    m_cpu = re.search(r"Time spent calculating\s*:\s*([0-9.eE+-]+)\s*seconds", out)
    cpu_s = float(m_cpu.group(1)) if m_cpu else 0.0
    retries = out.count("Increasing integrator accuracy")
    failed = out.count("failed. Energy conserved up to")
    de_vals = [float(x) for x in re.findall(r"AUDIT_E\s+\d+\s+\S+\s+(\S+)", out)]
    arr = np.array(de_vals, dtype=float) if de_vals else np.array([0.0])
    return {
        "var": var, "fam": fam, "tag": tag, "cpu_s": cpu_s,
        "calls": calls, "nfcn": nfcn, "nstep": nstep, "naccpt": naccpt, "nrejct": nrejct,
        "retries": retries, "failed": failed,
        "dE_n": int(len(de_vals)),
        "dE_mean": float(np.mean(arr)),
        "dE_abs_med": float(np.median(np.abs(arr))),
        "dE_abs_p95": float(np.percentile(np.abs(arr), 95)),
        "dE_abs_p99": float(np.percentile(np.abs(arr), 99)),
        "dE_abs_max": float(np.max(np.abs(arr))),
    }


def _make_orblib_in(src_in: Path, start: int, n_orb: int, sampling: int) -> str:
    out = []
    for l in src_in.read_text().splitlines():
        if "[starting orbit]" in l:
            l = f"{start}\t\t\t\t\t\t\t\t[starting orbit]"
        elif "[orbits to integrate" in l:
            l = f"{n_orb}\t\t\t\t\t\t\t\t[orbits to integrate]"
        elif "[accuracy]" in l:
            l = "1.0d-5\t\t\t\t\t\t\t\t[accuracy]"
        elif "[points per orbit]" in l:
            l = f"{sampling}\t\t\t\t\t\t\t\t[points per orbit]"
        elif re.search(r"\[weight, sigma of comp \d+ of kins psf \d+\]", l):
            l = f"{l.split()[0]} 0.0\t\t\t\t\t\t\t[weight, sigma (PSF=0)]"
        out.append(l)
    return "\n".join(out) + "\n"


def _prep_dir(run_dir: Path, bfile: str) -> None:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "infil").mkdir(parents=True)
    (run_dir / "datfil").mkdir(parents=True)
    for fn in os.listdir(M012 / "infil"):
        if fn.endswith(".dat") or fn == "parameters_pot.in":
            shutil.copy2(M012 / "infil" / fn, run_dir / "infil" / fn)
    os.symlink(M012 / "datfil" / bfile, run_dir / "datfil" / bfile)
    os.symlink(INTERP_V3, run_dir / "interpolgrid_v3")


def main() -> None:
    t1dir = ROOT / "t1_runs"
    KEYS = ("losvd", "pm", "qgrid")
    PAIRS = {
        "CODE_RKN_vs_DOP": ("dop853_new", "dprkn8"),
        "NOISE_DOP": ("dop853_new", "turbo_a098"),
        "NOISE_RKN": ("dprkn8", "dprkn8_a098"),
        "DOP_vs_OLD_TURBO": ("dop853_new", "turbo"),
    }

    run_stats = []
    for fam in ("orblib", "orblibbox"):
        for e in SHELLS:
            tag = f"{fam}_E{e:02d}"
            for vname in ("dop853_new", "dprkn8", "dprkn8_a098"):
                lp = t1dir / f"{vname}_s0.0_{tag}/datfil/{fam}.log"
                run_stats.append(_parse_log_stats(vname, fam, tag, lp))

    tot = {p: {k: [0.0, 0.0] for k in KEYS} for p in PAIRS}
    per_tag = {}
    for fam in ("orblib", "orblibbox"):
        for e in SHELLS:
            tag = f"{fam}_E{e:02d}"
            V = {
                "dop853_new": _load_safe(t1dir / f"dop853_new_s0.0_{tag}", fam, NB),
                "dprkn8": _load_safe(t1dir / f"dprkn8_s0.0_{tag}", fam, NB),
                "dprkn8_a098": _load_safe(t1dir / f"dprkn8_a098_s0.0_{tag}", fam, NB),
                "turbo": _load_safe(AUDIT_DIR / f"t1/turbo_s0.0_{tag}", fam, NB),
                "turbo_a098": _load_safe(AUDIT_DIR / f"t1/turbo_a098_s0.0_{tag}", fam, NB),
            }
            row = {}
            for pname, (vx, vy) in PAIRS.items():
                row[pname] = {}
                for k in KEYS:
                    d = V[vx][k] - V[vy][k]
                    l1_vec = np.abs(d).sum(1)
                    l1_sum = float(l1_vec.sum())
                    bias = float(np.abs(d.sum(0)).sum())
                    row[pname][k] = {"med": float(np.median(l1_vec)), "sum": l1_sum, "bias": bias}
                    tot[pname][k][0] += l1_sum
                    tot[pname][k][1] += bias
            per_tag[tag] = row
            c_l = row["CODE_RKN_vs_DOP"]["losvd"]["med"] / max(row["NOISE_DOP"]["losvd"]["med"], 1e-30)
            c_p = row["CODE_RKN_vs_DOP"]["pm"]["med"] / max(row["NOISE_DOP"]["pm"]["med"], 1e-30)
            c_q = row["CODE_RKN_vs_DOP"]["qgrid"]["med"] / max(row["NOISE_DOP"]["qgrid"]["med"], 1e-30)
            print(f"  {tag:13s}: CODE/NOISE_DOP med -> losvd={c_l:.2f} pm={c_p:.2f} qgrid={c_q:.2f}", flush=True)

    ratios = {}
    print("\n=== T1x TOTALS (CODE_RKN_vs_DOP vs NOISE_DOP vs NOISE_RKN) ===", flush=True)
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

    (RES / "t1x_summary.json").write_text(json.dumps({
        "run_stats": run_stats, "per_tag": per_tag, "total": tot, "ratios": ratios,
    }, indent=2))

    # Direct force-eval vs sampling/histogramming split on E15
    print("\n=== Direct Force vs Sampling Split (E15, 20 bundles) ===", flush=True)
    split_res = {}
    sdir = ROOT / "split_work"
    for fam, bfile in (("orblib", "begin.dat"), ("orblibbox", "beginbox.dat")):
        start = (15 - 1) * PER_SHELL + (I2 - 1) * 20 + 1
        split_res[fam] = {}
        for env_int in ("dop853", "dprkn8"):
            split_res[fam][env_int] = {}
            for samp in (500, 50000):
                rdir = sdir / f"{fam}_{env_int}_s{samp}"
                _prep_dir(rdir, bfile)
                in_txt = _make_orblib_in(M012 / "infil" / f"{fam}.in", start, NB, samp)
                env = os.environ.copy()
                env["DYNAMITE_INTEGRATOR"] = env_int
                env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
                r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
                t0 = time.perf_counter()
                p = subprocess.run([str(PROD_EXE)], cwd=rdir, env=env, input=in_txt, text=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
                wall = time.perf_counter() - t0
                r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
                cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
                m = re.search(r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)", p.stdout)
                nfcn = int(m.group(2)) if m else 0
                split_res[fam][env_int][str(samp)] = {"cpu_s": cpu, "wall_s": wall, "nfcn": nfcn}
                print(f"  [Split {fam:9s} {env_int:6s} samp={samp:5d}] cpu={cpu:6.2f}s nfcn={nfcn:10d}", flush=True)
    (RES / "split_summary.json").write_text(json.dumps(split_res, indent=2))
    shutil.rmtree(t1dir, ignore_errors=True)
    shutil.rmtree(sdir, ignore_errors=True)
    print("FINISH_BATCH1_DONE", flush=True)


if __name__ == "__main__":
    main()
