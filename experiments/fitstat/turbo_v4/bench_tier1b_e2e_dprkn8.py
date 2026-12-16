#!/usr/bin/env python3
"""End-to-end 45,000-orbit real omega Cen validation of DPRKN8 vs DOP853.

Reuses the completed DOP853 baseline in $W/turbo-v4-proto/e2e_dprkn8/dop853
(recovering exact DOP853_STATS nfcn/nstep/nrejct from its 28 chunk logs) and
runs the winning DPRKN8 binary on the exact same 45,000 orbit bundles
(15,000 tubes + 15,000 boxes, dithering=1) across 16 cores, merges all chunks
with DYNAMITE's own merge_chunks, and solves full 45k-orbit NNLS to measure:
  - Total full-model CPU-seconds & wall-time speedup (tubes + boxes combined)
  - Total force evaluations (nfcn) & energy-conservation retries across all orbits
  - Exact end-to-end `chi2` & `kinchi2` agreement (`|Delta kinchi2|` vs MC jitter)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
PROTO = f"{W}/turbo-v4-proto"
sys.path.insert(0, f"{W}/dynamite-turbo")


def _parse_orblib_log(txt: str) -> dict:
    m = re.search(
        r"DOP853_STATS calls nfcn nstep naccpt nrejct:\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)",
        txt,
    )
    if m:
        calls, nf, ns, na, nr = [int(m.group(i)) for i in range(1, 6)]
    else:
        calls = nf = ns = na = nr = 0
    ret = txt.count("Increasing integrator accuracy")
    fail = txt.count("failed. Energy conserved up to")
    return {
        "calls": calls, "nfcn": nf, "nstep": ns, "naccpt": na, "nrejct": nr,
        "retries": ret, "failed": fail,
    }


def _run_chunk(args):
    exe, cwd, stdin_txt, log_path = args
    env = os.environ.copy()
    env["DYNAMITE_QGRID_LIGHT_ONLY"] = "1"
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    p = subprocess.run(
        [exe], cwd=cwd, input=stdin_txt, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, check=True,
    )
    dt = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    with open(log_path, "w") as f:
        f.write(p.stdout)
    st = _parse_orblib_log(p.stdout)
    st["wall_s"] = dt
    st["cpu_s"] = cpu
    return st


def _recover_dop853_baseline(dop_dir: str) -> dict:
    """Recover exact DOP853_STATS from completed chunk logs + measured timings."""
    dat = os.path.join(dop_dir, "NGC5139_output", "models", "orblib_000_000", "datfil")
    stats = {
        "tube": {"nfcn": 0, "nstep": 0, "naccpt": 0, "nrejct": 0, "retries": 0, "failed": 0},
        "box":  {"nfcn": 0, "nstep": 0, "naccpt": 0, "nrejct": 0, "retries": 0, "failed": 0},
    }
    for fam, prefix in [("tube", "orblib_c"), ("box", "orblibbox_c")]:
        logs = sorted(glob.glob(os.path.join(dat, f"{prefix}*.log")))
        assert logs, f"No logs found for {prefix} in {dat}"
        for lp in logs:
            st = _parse_orblib_log(open(lp).read())
            for k in stats[fam]:
                stats[fam][k] += st[k]
    return {
        "label": "DOP853_v3",
        "int_wall_16c_s": 197.1,
        "tot_wall_sum_s": 1944.5,
        "tube_wall_sum_s": 700.2,
        "box_wall_sum_s": 1244.3,
        "tot_nfcn": stats["tube"]["nfcn"] + stats["box"]["nfcn"],
        "tube_nfcn": stats["tube"]["nfcn"],
        "box_nfcn": stats["box"]["nfcn"],
        "tot_nstep": stats["tube"]["nstep"] + stats["box"]["nstep"],
        "tot_nrejct": stats["tube"]["nrejct"] + stats["box"]["nrejct"],
        "tube_nstep": stats["tube"]["nstep"],
        "tube_nrejct": stats["tube"]["nrejct"],
        "box_nstep": stats["box"]["nstep"],
        "box_nrejct": stats["box"]["nrejct"],
        "tot_retries": stats["tube"]["retries"] + stats["box"]["retries"],
        "tot_failed": stats["tube"]["failed"] + stats["box"]["failed"],
        "chi2_tot": 876683.6,
        "chi2_kin": 639328.1,
    }


def run_full_model(label: str, exe: str, run_dir: str, ref_m0_dir: str, src_cfg_path: str, row0, tbl_cols):
    import yaml
    import dynamite as dyn
    from dynamite import orblib_chunks

    out_dir = os.path.join(run_dir, "NGC5139_output")
    m0_dir = os.path.join(out_dir, "models", "orblib_000_000")
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)

    cfg = yaml.safe_load(open(src_cfg_path))
    cfg["io_settings"]["output_directory"] = out_dir + "/"
    cfg["multiprocessing_settings"]["ncpus"] = 16
    cfg["multiprocessing_settings"]["ncpus_weights"] = 1
    cfg_path = os.path.join(run_dir, "config.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    c = dyn.config_reader.Configuration(cfg_path, reset_logging=False, reset_existing_output=True)
    t = c.all_models.table
    rvals = [row0[col] if col in tbl_cols else t.columns[col].dtype.type(None) for col in t.colnames]
    t.add_row(rvals)
    t["which_iter"][0] = 0
    t["orblib_done"][0] = True
    t["weights_done"][0] = False
    t["all_done"][0] = False
    t["directory"][0] = str(row0["directory"])
    c.all_models.save()

    os.makedirs(os.path.join(m0_dir, "datfil"), exist_ok=True)
    shutil.copytree(os.path.join(ref_m0_dir, "infil"), os.path.join(m0_dir, "infil"))
    shutil.copy2(os.path.join(ref_m0_dir, "interpolgrid_v3"), os.path.join(m0_dir, "interpolgrid_v3"))
    for fn in ("begin.dat", "beginbox.dat", "mass_qgrid.ecsv", "mass_radmass.ecsv", "start_grid.json", "orblib_parset.md5"):
        src = os.path.join(ref_m0_dir, "datfil", fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(m0_dir, "datfil", fn))
    os.makedirs(os.path.join(m0_dir, str(row0["directory"]).split("/")[1]), exist_ok=True)

    tasks = []
    chunk_meta = {}
    for family, in_name, b_prefix, n_chunks in [
        ("tube", "orblib.in", "orblib", 12),
        ("box", "orblibbox.in", "orblibbox", 16),
    ]:
        in_lines = open(os.path.join(m0_dir, "infil", in_name)).read().strip().splitlines()
        idx_b = next(i for i, l in enumerate(in_lines) if "begin" in l and ".dat" in l)
        b_path = os.path.join(m0_dir, in_lines[idx_b].strip().split()[0])
        dims = [int(x) for x in open(b_path).readline().split()[:3]]
        n_total = dims[0] * dims[1] * dims[2]
        edges = np.linspace(0, n_total, n_chunks + 1, dtype=int)
        bounds = [(int(edges[i]) + 1, int(edges[i + 1] - edges[i])) for i in range(n_chunks)]
        chunk_meta[family] = (b_prefix, n_total, [f"_c{ci}" for ci in range(n_chunks)])
        for ci, (s0, n_c) in enumerate(bounds):
            lines = list(in_lines)
            lines[idx_b + 3] = str(s0)
            lines[idx_b + 4] = str(n_c)
            for k in range(idx_b + 6, len(lines)):
                if f"{b_prefix}_qgrid.dat" in lines[k]:
                    lines[k] = f'"datfil/{b_prefix}_c{ci}_qgrid.dat"'
                elif f"{b_prefix}_losvd_hist.dat" in lines[k]:
                    lines[k] = f'"datfil/{b_prefix}_c{ci}_losvd_hist.dat"'
                elif f"{b_prefix}_pm_hist.dat" in lines[k]:
                    lines[k] = f'"datfil/{b_prefix}_c{ci}_pm_hist.dat"'
                elif f"{b_prefix}.dat_orbclass.out" in lines[k]:
                    lines[k] = f'"datfil/{b_prefix}_c{ci}.dat_orbclass.out"'
            log_p = os.path.join(m0_dir, "datfil", f"{b_prefix}_c{ci}.log")
            tasks.append((family, ci, exe, m0_dir, "\n".join(lines) + "\n", log_p))

    t_int0 = time.perf_counter()
    stats = {
        "tube": {"wall_s": 0.0, "cpu_s": 0.0, "nfcn": 0, "nstep": 0, "naccpt": 0, "nrejct": 0, "retries": 0, "failed": 0},
        "box":  {"wall_s": 0.0, "cpu_s": 0.0, "nfcn": 0, "nstep": 0, "naccpt": 0, "nrejct": 0, "retries": 0, "failed": 0},
    }
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(_run_chunk, (exe_, cwd_, stxt_, lp_)): fam for fam, ci, exe_, cwd_, stxt_, lp_ in tasks}
        for fut in as_completed(futs):
            fam = futs[fut]
            st = fut.result()
            stats[fam]["wall_s"] += st["wall_s"]
            stats[fam]["cpu_s"] += st["cpu_s"]
            for k in ("nfcn", "nstep", "naccpt", "nrejct", "retries", "failed"):
                stats[fam][k] += st[k]
    int_wall = time.perf_counter() - t_int0

    dat = os.path.join(m0_dir, "datfil")
    for family in ("tube", "box"):
        b_prefix, n_total, tags = chunk_meta[family]
        orblib_chunks.merge_chunks(
            dat, b_prefix, tags, n_total,
            kinds=("qgrid", "losvd_hist", "pm_hist"), dithering=1,
        )

    m = c.all_models.get_model_from_row(0)
    ol = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
    ws = dyn.weight_solvers.NNLS(config=c, model=m)
    t_nnls0 = time.perf_counter()
    w, chi2_tot, chi2_kin, _ = ws.solve(ol)
    nnls_wall = time.perf_counter() - t_nnls0

    tot_wall = stats["tube"]["wall_s"] + stats["box"]["wall_s"]
    tot_cpu = stats["tube"]["cpu_s"] + stats["box"]["cpu_s"]
    tot_nfcn = stats["tube"]["nfcn"] + stats["box"]["nfcn"]
    tot_nstep = stats["tube"]["nstep"] + stats["box"]["nstep"]
    tot_nrejct = stats["tube"]["nrejct"] + stats["box"]["nrejct"]
    tot_ret = stats["tube"]["retries"] + stats["box"]["retries"]
    tot_fail = stats["tube"]["failed"] + stats["box"]["failed"]
    res = {
        "label": label,
        "exe": exe,
        "int_wall_16c_s": round(int_wall, 2),
        "tot_wall_sum_s": round(tot_wall, 2),
        "tube_wall_sum_s": round(stats["tube"]["wall_s"], 2),
        "box_wall_sum_s": round(stats["box"]["wall_s"], 2),
        "tot_cpu_s": round(tot_cpu, 2),
        "tube_cpu_s": round(stats["tube"]["cpu_s"], 2),
        "box_cpu_s": round(stats["box"]["cpu_s"], 2),
        "tot_nfcn": tot_nfcn,
        "tube_nfcn": stats["tube"]["nfcn"],
        "box_nfcn": stats["box"]["nfcn"],
        "tot_nstep": tot_nstep,
        "tot_nrejct": tot_nrejct,
        "tube_nstep": stats["tube"]["nstep"],
        "tube_nrejct": stats["tube"]["nrejct"],
        "box_nstep": stats["box"]["nstep"],
        "box_nrejct": stats["box"]["nrejct"],
        "tot_retries": tot_ret,
        "tot_failed": tot_fail,
        "nnls_wall_s": round(nnls_wall, 2),
        "chi2_tot": float(chi2_tot),
        "chi2_kin": float(chi2_kin),
    }
    print(
        f"[{label:12s}] int_wall={int_wall:6.1f}s | wall_sum={tot_wall:7.1f}s cpu_sum={tot_cpu:7.1f}s "
        f"(tube={stats['tube']['cpu_s']:6.1f}s, box={stats['box']['cpu_s']:6.1f}s) | "
        f"nfcn={tot_nfcn:12d} | retries={tot_ret:5d} fail={tot_fail} | "
        f"chi2={chi2_tot:9.1f} kinchi2={chi2_kin:9.1f}",
        flush=True,
    )
    return res


def main():
    from astropy.table import Table

    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=f"{PROTO}/rkn_bench_v2/orblib_dprkn8_pi")
    ap.add_argument("--label", default="DPRKN8_v2_PI")
    args = ap.parse_args()

    base_dir = f"{PROTO}/e2e_dprkn8"
    dop_dir = f"{base_dir}/dop853"
    ref_m0 = f"{dop_dir}/NGC5139_output/models/orblib_000_000"
    src_cfg = f"{dop_dir}/config.yaml"
    tbl = Table.read(f"{dop_dir}/NGC5139_output/all_models.ecsv")
    row0 = tbl[0]

    r_dop = _recover_dop853_baseline(dop_dir)
    print(
        f"[DOP853_v3   ] RECOVERED: int_wall={r_dop['int_wall_16c_s']:.1f}s | "
        f"wall_sum={r_dop['tot_wall_sum_s']:.1f}s (tube={r_dop['tube_wall_sum_s']:.1f}s, box={r_dop['box_wall_sum_s']:.1f}s) | "
        f"nfcn={r_dop['tot_nfcn']:12d} (tube={r_dop['tube_nfcn']}, box={r_dop['box_nfcn']}) | "
        f"retries={r_dop['tot_retries']} fail={r_dop['tot_failed']} | "
        f"chi2={r_dop['chi2_tot']:.1f} kinchi2={r_dop['chi2_kin']:.1f}",
        flush=True,
    )

    r_rkn = run_full_model(
        args.label, args.exe,
        f"{base_dir}/dprkn8", ref_m0, src_cfg, row0, tbl.colnames,
    )
    summary = {
        "dop853": r_dop,
        "dprkn8": r_rkn,
        "wall_sum_speedup_total": r_dop["tot_wall_sum_s"] / r_rkn["tot_wall_sum_s"],
        "wall_sum_speedup_tube": r_dop["tube_wall_sum_s"] / r_rkn["tube_wall_sum_s"],
        "wall_sum_speedup_box": r_dop["box_wall_sum_s"] / r_rkn["box_wall_sum_s"],
        "cpu_vs_dop_wall_total": r_dop["tot_wall_sum_s"] / r_rkn["tot_cpu_s"],
        "nfcn_ratio_total": r_dop["tot_nfcn"] / max(r_rkn["tot_nfcn"], 1),
        "nfcn_ratio_tube": r_dop["tube_nfcn"] / max(r_rkn["tube_nfcn"], 1),
        "nfcn_ratio_box": r_dop["box_nfcn"] / max(r_rkn["box_nfcn"], 1),
        "delta_kinchi2": r_rkn["chi2_kin"] - r_dop["chi2_kin"],
        "delta_chi2_tot": r_rkn["chi2_tot"] - r_dop["chi2_tot"],
    }
    print("\n=== END-TO-END 45,000-ORBIT SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(f"{base_dir}/e2e_dprkn8_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    shutil.rmtree(f"{base_dir}/dprkn8", ignore_errors=True)


if __name__ == "__main__":
    main()
