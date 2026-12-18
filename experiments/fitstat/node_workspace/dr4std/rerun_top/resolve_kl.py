#!/usr/bin/env python3
"""Re-solve-only (no re-integration) of rerun_top + grid top-5 libraries under KL (v3kl).

Purpose (Task 4, report 21):
  Measures pooled library-realisation noise sigma_mc under the adopted regulariser
  (pearson_kl_mrad, lambda=10, admm_rho=0.3, admm_polish_gap=1e-6, production mass rows)
  on the exact same 16 orbit libraries as the production-ridge rerun_top (top-5 grid models:
  4 seeds for 012_002; 3 seeds each for 007_001, 013_010, 011_003, 007_003), and checks
  whether KL changes the top-5 ranking.

Method:
  Symlinks each source orbit library into a fresh working directory under --out-dir (read-only
  on dr4std/grid and dr4std/rerun_top), runs v3kl NNLS weight solving only, and writes
  results incrementally after every single solve.

Inputs : --code-dir (v3kl checkout with libfast_orblib.so), --subset (all|part1|part2),
         --out-dir (default $W/dr4std/rerun_top/kl10_resolve).
Outputs: <out_dir>/summary_<subset>.json (updated after every library) and per-solve dirs.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
GRID_OUT = W / "dr4std/grid/NGC5139_output"
GRID_CFG = W / "dr4std/grid/config_turbo_v3.yaml"
RERUN_ROOT = W / "dr4std/rerun_top"

# 16 libraries: (model_label, seed, src_output_dir, rel_dir)
TOP5_GRID = [
    ("012_002", "orblib_012_002/ml02.91/", "orblib_000_000/ml02.91/"),
    ("007_001", "orblib_007_001/ml02.91/", "orblib_000_001/ml02.91/"),
    ("013_010", "orblib_013_010/ml02.88/", "orblib_000_002/ml02.88/"),
    ("011_003", "orblib_011_003/ml02.88/", "orblib_000_003/ml02.88/"),
    ("007_003", "orblib_007_003/ml02.86/", "orblib_000_004/ml02.86/"),
]


def build_jobs() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for label, grid_rel, rerun_rel in TOP5_GRID:
        jobs.append({"id": f"{label}_s4242", "model": label, "seed": 4242, "src_out": GRID_OUT, "rel_dir": grid_rel})
        jobs.append({"id": f"{label}_s4243", "model": label, "seed": 4243, "src_out": RERUN_ROOT / "seed4243/NGC5139_output", "rel_dir": rerun_rel})
        jobs.append({"id": f"{label}_s4244", "model": label, "seed": 4244, "src_out": RERUN_ROOT / "seed4244/NGC5139_output", "rel_dir": rerun_rel})
    jobs.append({"id": "012_002_s4245", "model": "012_002", "seed": 4245, "src_out": RERUN_ROOT / "seed4245/NGC5139_output", "rel_dir": "orblib_000_000/ml02.91/"})
    return jobs


def _needs_resolve(res_file: Path, recheck_uncertified: bool) -> bool:
    if not res_file.exists():
        return True
    if not recheck_uncertified:
        return False
    d = json.loads(res_file.read_text())
    tail = (d.get("admm_lines") or [""])[-1]
    if "ADMM" in tail and "optimal" in tail:
        return False
    m = re.search(r"gap=([0-9.eE+-]+)", tail)
    if m and float(m.group(1)) <= 1e-4:
        return False
    print(f"[{d.get('id', res_file.parent.name)}] re-solving uncertified result: {tail}", flush=True)
    return True


def solve_one(
    job: dict[str, Any],
    out_root: Path,
    dyn,
    mass_mode: str | None,
    solver: str = "mf_wseqp",
    precision: str = "mixed",
    mf_tol: float = 1e-10,
    recheck_uncertified: bool = False,
) -> dict[str, Any]:
    run_dir = out_root / job["id"]
    res_file = run_dir / "result.json"
    if not _needs_resolve(res_file, recheck_uncertified):
        print(f"[{job['id']}] already done, loading {res_file}", flush=True)
        return json.loads(res_file.read_text())

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    src_out = Path(job["src_out"])
    rel = job["rel_dir"].rstrip("/")
    orb_dir, ml_dir = rel.split("/")

    t_all = Table.read(src_out / "all_models.ecsv")
    matches = [i for i, r in enumerate(t_all) if str(r["directory"]).strip().rstrip("/") == rel]
    if len(matches) != 1:
        raise RuntimeError(f"{job['id']}: {len(matches)} matches for {rel} in {src_out}/all_models.ecsv")
    row_i = matches[0]
    row = t_all[row_i]

    ref_w_path = src_out / "models" / rel / "orbit_weights.ecsv"
    ref_w = np.asarray(Table.read(ref_w_path)["weights"], dtype=np.float64)

    out_dyn = run_dir / "NGC5139_output"
    mod_dir = out_dyn / "models" / orb_dir
    (mod_dir / "datfil").mkdir(parents=True)
    (mod_dir / ml_dir).mkdir(parents=True)

    src_mod = src_out / "models" / orb_dir
    for p in os.listdir(src_mod):
        if p not in ("datfil", ml_dir):
            os.symlink(src_mod / p, mod_dir / p)
    for p in os.listdir(src_mod / "datfil"):
        if not p.endswith(".npz"):
            os.symlink(src_mod / "datfil" / p, mod_dir / "datfil" / p)
    shutil.copy2(src_out / "mass_aper.ecsv", out_dyn / "mass_aper.ecsv")

    t1 = t_all[[row_i]]
    for k in ("weights_done", "all_done"):
        if k in t1.colnames:
            t1[k] = False
    for k in ("chi2", "kinchi2", "kinmapchi2"):
        if k in t1.colnames:
            t1[k] = np.nan
    t1.write(out_dyn / "all_models.ecsv", format="ascii.ecsv", overwrite=True)

    cfg = yaml.safe_load(GRID_CFG.read_text())
    cfg["io_settings"]["output_directory"] = str(out_dyn) + "/"
    wss = cfg["weight_solver_settings"]
    wss.pop("ridge_lambda", None)
    wss["nnls_solver"] = str(solver)
    wss["ridge_mode"] = "pearson_kl_mrad"
    wss["ridge_kl_lambda"] = 10.0
    if solver == "mf_wseqp":
        wss["mf_wseqp_tol"] = float(mf_tol)
        wss["mf_wseqp_precision"] = str(precision)
        wss["mf_wseqp_max_rounds"] = 60
    else:
        wss["admm_rho"] = 0.3
        wss["admm_polish_gap"] = 1e-6
        wss["admm_max_iters"] = 20000
    if mass_mode is not None:
        wss["intrinsic_mass_mode"] = mass_mode

    cfg_path = run_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    c = dyn.config_reader.Configuration(
        str(cfg_path), reset_logging=True, user_logfile=str(run_dir / "dynamite"), reset_existing_output=False
    )
    model = c.all_models.get_model_from_row(0)
    orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=model.directory_noml, parset=model.parset)
    t0 = time.perf_counter()
    model.get_weights(orblib=orblib)
    wall = time.perf_counter() - t0

    wt = Table.read(Path(model.directory) / "orbit_weights.ecsv")
    new_w = np.asarray(wt["weights"], dtype=np.float64)
    np.save(run_dir / "weights.npy", new_w)
    logtxt = "".join(Path(f).read_text() for f in glob.glob(str(run_dir / "dynamite*")))
    admm_lines = re.findall(r"(?:ADMM (?:QP: status|done)|MF-WSEQP|WSEQP).*", logtxt)[-3:]
    kl_lines = re.findall(r"pearson_kl.*", logtxt)[-2:]

    res = {
        "id": job["id"],
        "model": job["model"],
        "seed": job["seed"],
        "src_rel": job["rel_dir"],
        "wall_s": round(wall, 1),
        "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
        "prod_chi2": float(row["chi2"]),
        "prod_kinchi2": float(row["kinchi2"]),
        "kl_chi2": float(model.chi2),
        "kl_kinchi2": float(model.kinchi2),
        "n_support_kl": int((new_w > 0).sum()),
        "n_support_prod": int((ref_w > 0).sum()),
        "meta": {k: (v if isinstance(v, (int, float, str, bool)) else str(v)) for k, v in wt.meta.items()},
        "admm_lines": admm_lines,
        "kl_lines": kl_lines,
    }
    res_file.write_text(json.dumps(res, indent=1))
    print(
        f"[{job['id']}] DONE {wall:.1f}s | prod_kin={res['prod_kinchi2']:.2f} kl_kin={res['kl_kinchi2']:.2f} "
        f"| nnz={res['n_support_kl']} | {admm_lines[-1] if admm_lines else ''}",
        flush=True,
    )
    return res


def compute_sigma_mc(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_mod: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_mod.setdefault(r["model"], []).append(r)

    stats = {}
    ss_prod = ss_kl = 0.0
    dof = 0
    for m, rows in by_mod.items():
        pk = np.array([r["prod_kinchi2"] for r in rows], dtype=np.float64)
        kk = np.array([r["kl_kinchi2"] for r in rows], dtype=np.float64)
        n = len(rows)
        sd_p = float(np.std(pk, ddof=1)) if n > 1 else np.nan
        sd_k = float(np.std(kk, ddof=1)) if n > 1 else np.nan
        if n > 1:
            ss_prod += float(np.sum((pk - pk.mean()) ** 2))
            ss_kl += float(np.sum((kk - kk.mean()) ** 2))
            dof += n - 1
        stats[m] = {
            "n_seeds": n,
            "prod_mean": round(float(pk.mean()), 2),
            "prod_sd": round(sd_p, 2) if np.isfinite(sd_p) else None,
            "kl_mean": round(float(kk.mean()), 2),
            "kl_sd": round(sd_k, 2) if np.isfinite(sd_k) else None,
            "seeds": {str(r["seed"]): {"prod": round(r["prod_kinchi2"], 2), "kl": round(r["kl_kinchi2"], 2)} for r in rows},
        }
    pooled_prod = float(np.sqrt(ss_prod / dof)) if dof > 0 else np.nan
    pooled_kl = float(np.sqrt(ss_kl / dof)) if dof > 0 else np.nan
    rank_prod = sorted(stats.keys(), key=lambda k: stats[k]["prod_mean"])
    rank_kl = sorted(stats.keys(), key=lambda k: stats[k]["kl_mean"])
    return {
        "dof": dof,
        "pooled_sigma_mc_prod": round(pooled_prod, 2) if np.isfinite(pooled_prod) else None,
        "pooled_sigma_mc_kl": round(pooled_kl, 2) if np.isfinite(pooled_kl) else None,
        "rank_prod_by_mean": rank_prod,
        "rank_kl_by_mean": rank_kl,
        "per_model": stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", type=Path, default=W / "dynamite-prod-v2")
    ap.add_argument("--out-dir", type=Path, default=RERUN_ROOT / "kl10_resolve")
    ap.add_argument("--subset", choices=("all", "part1", "part2"), default="all")
    ap.add_argument("--mass-mode", default=None, help="Optional override for intrinsic_mass_mode")
    ap.add_argument("--solver", choices=("mf_wseqp", "admm"), default="mf_wseqp")
    ap.add_argument("--precision", choices=("mixed", "float64"), default="mixed")
    ap.add_argument("--mf-tol", type=float, default=1e-10)
    ap.add_argument("--recheck-uncertified", action="store_true")
    ap.add_argument("--only", default=None, help="Comma-separated job IDs to run")
    args = ap.parse_args()

    sys.path.insert(0, str(args.code_dir))
    import dynamite as dyn
    from dynamite import weight_solvers as ws

    assert Path(dyn.__file__).resolve().is_relative_to(args.code_dir.resolve()), dyn.__file__
    assert ws._fast_orblib.available(), f"libfast_orblib.so missing in {args.code_dir}"

    all_jobs = build_jobs()
    if args.only:
        want = set(args.only.split(","))
        jobs = [j for j in all_jobs if j["id"] in want]
    elif args.subset == "part1":
        jobs = all_jobs[:8]
    elif args.subset == "part2":
        jobs = all_jobs[8:]
    else:
        jobs = all_jobs

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    sum_path = args.out_dir / f"summary_{args.subset}.json"
    for job in jobs:
        res = solve_one(
            job,
            args.out_dir,
            dyn,
            args.mass_mode,
            solver=args.solver,
            precision=args.precision,
            mf_tol=args.mf_tol,
            recheck_uncertified=args.recheck_uncertified,
        )
        results.append(res)
        # Also aggregate ALL finished result.json files across part1+part2
        all_done = [json.loads(p.read_text()) for p in sorted(args.out_dir.glob("*/result.json"))]
        payload = {"subset": args.subset, "n_done_subset": len(results), "n_done_total": len(all_done),
                   "stats_total": compute_sigma_mc(all_done), "results_subset": results}
        sum_path.write_text(json.dumps(payload, indent=1))
        tmp_comb = args.out_dir / f"summary_combined.json.tmp.{args.subset}"
        tmp_comb.write_text(json.dumps({"n_done": len(all_done), "stats": compute_sigma_mc(all_done), "results": all_done}, indent=1))
        os.replace(tmp_comb, args.out_dir / "summary_combined.json")

    print(f"[resolve_kl] {args.subset} COMPLETE -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
