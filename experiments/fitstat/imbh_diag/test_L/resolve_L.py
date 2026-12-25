#!/usr/bin/env python3
"""IMBH diagnosis Test L: does the weight-solver regulariser create the +71 point-mass penalty of Test 2?

Re-solves (no integration) 4 Test 2 models with ridge_kl_lambda in LAMS, on their existing libraries, by
reusing Test 3's resolve_t3.solve()/decompose() with its module globals pointed at Test 2:
G3_OUT -> decoupled_sbh/out_fin<tag> (library symlinked, read-only), G3_CFG -> a per-lambda copy of
decoupled_sbh/config_fin<tag>.yaml (only the ridge keys changed), PACKS -> decoupled_sbh/input (same pack).
Outputs: test_L/resolve/lam<L>/fin<tag>/<orblib>_ml02.45/ (fresh tree, nothing in decoupled_sbh written) and
test_L/results/lam<L>__<model>.json (solver result + per-dataset/per-shell decomposition).
lambda "off" removes ridge_mode (= lambda 0; DYNAMITE rejects ridge_kl_lambda <= 0 with the mode on).
Usage: resolve_L.py [--lams off,0p05,0p5,5,50] [--models ...] [--part k --nparts n] [--dry]
  --dry: build config + run tree + NNLS object (validates ridge settings) for each pair, no solve.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
DEC = W / "dr4std/imbh_diag/decoupled_sbh"
T3 = W / "dr4std/imbh_diag/t3_pack_nomember"
HERE = W / "dr4std/imbh_diag/test_L"
LAMS = {"off": None, "0p05": 0.05, "0p5": 0.5, "5": 5.0, "50": 50.0}
MODELS = {"fin1_mbh100": ("1", 100.0), "fin0_mbh15000": ("0", 15000.0),
          "fin0_mbh30000": ("0", 30000.0), "fin1_mbh15000": ("1", 15000.0)}


def lam_config(tag: str, lk: str) -> Path:
    cfg = yaml.safe_load((DEC / f"config_fin{tag}.yaml").read_text())
    ws = cfg["weight_solver_settings"]
    assert ws["ridge_mode"] == "pearson_kl_mrad" and float(ws["ridge_kl_lambda"]) == 0.5, ws
    if LAMS[lk] is None:
        del ws["ridge_mode"]
    else:
        ws["ridge_kl_lambda"] = LAMS[lk]
    p = HERE / "cfg" / f"config_fin{tag}_lam{lk}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lams", default=",".join(LAMS))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if os.environ.get("DYNAMITE_PM_FLOAT32") != "1" or os.environ.get("OMP_PROC_BIND", "").lower() != "false":
        sys.exit("set DYNAMITE_PM_FLOAT32=1 and OMP_PROC_BIND=false (Grid v3 stack)")
    for p in (str(T3), str(W / "dynamite_analysis-prod"), str(W / "dynamite-prod")):
        sys.path.insert(0, p)
    import dynamite as dyn
    import resolve_t3 as r3

    jobs = [(lk, m) for lk in a.lams.split(",") for m in a.models.split(",")][a.part :: a.nparts]
    res_dir = HERE / ("dry" if a.dry else "results")
    res_dir.mkdir(parents=True, exist_ok=True)
    for lk, m in jobs:
        tag, mbh = MODELS[m]
        src = DEC / f"out_fin{tag}"
        t = Table.read(src / "all_models.ecsv")
        rows = [i for i in range(len(t)) if float(t["m-bh"][i]) == mbh]
        assert len(rows) == 1 and bool(t["all_done"][rows[0]]), (m, rows)
        row = rows[0]
        variant = f"lam{lk}/fin{tag}"
        r3.G3_OUT, r3.G3_CFG, r3.HERE = src, lam_config(tag, lk), HERE / ("dry" if a.dry else ".")
        r3.PACKS = {variant: DEC / "input"}
        f = res_dir / f"lam{lk}__{m}.json"
        if f.exists():
            continue
        if a.dry:  # same tree + config as solve(), then only construct the solver
            run_dir = r3.HERE / "resolve" / variant / str(t["directory"][row]).strip().rstrip("/").replace("/", "_")
            if not run_dir.exists():
                run_dir.mkdir(parents=True)
                out = r3.link_library(t[row], run_dir)
                t1 = t[[row]]
                t1.write(out / "all_models.ecsv", format="ascii.ecsv", overwrite=True)
                r3.write_config(out, run_dir, r3.PACKS[variant])
            c = dyn.config_reader.Configuration(str(run_dir / "config.yaml"), reset_logging=True,
                                                user_logfile=str(run_dir / "dynamite"), reset_existing_output=False)
            model = c.all_models.get_model_from_row(0)
            ws = dyn.weight_solvers.NNLS(config=c, model=model)
            f.write_text(json.dumps({"model": m, "lam": lk, "ridge_kl": ws.ridge_kl, "dir": model.directory}))
            print(f"[dry] {m} lam={lk}: ridge_kl={ws.ridge_kl} dir={model.directory}", flush=True)
            continue
        cfg = r3.solve(row, variant, dyn)
        dec = r3.decompose(cfg, 0)
        solved = json.loads((cfg.parent / "solved.json").read_text())
        rec = {"model": m, "lam_key": lk, "lam": LAMS[lk], "f_in_tag": tag, "m_bh": mbh, "test2_row": row,
               "test2_kinchi2": float(t["kinchi2"][row]), "solved": solved, "decomp": dec}
        f.write_text(json.dumps(rec, indent=1, default=float))
        print(f"[L] {m} lam={lk}: kin={dec['recon_kinchi2']:.2f} (test2 lam0.5 {rec['test2_kinchi2']:.2f}) "
              f"hst={dec['datasets']['hst_pm']['chi2_kin']:.2f} wall={solved['wall_s']}s", flush=True)
    print(f"part {a.part}/{a.nparts} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
