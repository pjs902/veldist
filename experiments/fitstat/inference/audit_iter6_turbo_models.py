#!/usr/bin/env python3
"""Rigorous read-only scientific & numerical audit of dr4grid iter 6 (dynamite-turbo v3)
against Legacy iter 0..5 models.

NEVER modifies anything inside NGC5139_output/ or dynamite-turbo/.
Outputs audit JSON + diagnostic plots into $W/dr4std/inference/dr4grid_posterior/audit_iter6/.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import numpy as np
import yaml
from astropy.table import Table

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
GRID = f"{W}/dr4std/grid"
OUT = f"{GRID}/NGC5139_output"
AUDIT_DIR = f"{W}/dr4std/inference/dr4grid_posterior/audit_iter6"


def _diff_dicts(d1, d2, path=""):
    diffs = []
    keys = sorted(set(d1.keys()) | set(d2.keys()))
    for k in keys:
        p = f"{path}.{k}" if path else str(k)
        if k not in d1:
            diffs.append((p, "<MISSING>", d2[k]))
        elif k not in d2:
            diffs.append((p, d1[k], "<MISSING>"))
        elif isinstance(d1[k], dict) and isinstance(d2[k], dict):
            diffs.extend(_diff_dicts(d1[k], d2[k], p))
        elif d1[k] != d2[k]:
            diffs.append((p, d1[k], d2[k]))
    return diffs


def audit_configs():
    c_leg = yaml.safe_load(open(f"{GRID}/config.yaml"))
    c_v3 = yaml.safe_load(open(f"{GRID}/config_turbo_v3.yaml"))
    diffs = _diff_dicts(c_leg, c_v3)
    print("=== 1. SEMANTIC YAML DIFF: config.yaml (Legacy) vs config_turbo_v3.yaml ===")
    for p, v1, v2 in diffs:
        print(f"  {p}:")
        print(f"    Legacy  : {v1}")
        print(f"    Turbo v3: {v2}")
    return diffs


def _inspect_model_files(m_dir: str):
    info = {}
    # Weights file
    wfs = sorted(glob.glob(os.path.join(m_dir, "*weights*.ecsv")) + glob.glob(os.path.join(m_dir, "nnls_weights*")))
    if wfs:
        wt = Table.read(wfs[0])
        w = np.asarray(wt["weights"], dtype=np.float64)
        info["weights_file"] = os.path.basename(wfs[0])
        info["n_orbs"] = int(w.size)
        info["w_sum"] = float(w.sum())
        info["w_min"] = float(w.min())
        info["w_max"] = float(w.max())
        info["w_nnz"] = int(np.sum(w > 1e-12))
        info["w_nan"] = int(np.sum(~np.isfinite(w)))
        # Top-5 orbit weight concentration
        w_sorted = np.sort(w)[::-1]
        info["w_top10_frac"] = float(w_sorted[:10].sum() / max(w.sum(), 1e-30))
        info["w_eff_n"] = float((w.sum() ** 2) / max(np.sum(w ** 2), 1e-30))
        if "orbtype" in wt.colnames:
            ot = np.asarray(wt["orbtype"])
            info["orbtype_fracs"] = {str(k): float(w[ot == k].sum()) for k in sorted(set(ot))}
    # Check any KKT / meta / solver yaml or ecsv in m_dir
    for fn in sorted(os.listdir(m_dir)):
        if fn.endswith(".yaml") or "kkt" in fn.lower() or "stat" in fn.lower() or "meta" in fn.lower():
            info.setdefault("extra_files", []).append(fn)
    # Check orblib logs in parent dir
    orb_dir = os.path.dirname(m_dir.rstrip("/"))
    dat = os.path.join(orb_dir, "datfil")
    if os.path.isdir(dat):
        logs = sorted(glob.glob(os.path.join(dat, "*.log")))
        retries = 0
        failed = 0
        rmin_hits = None
        rmax_hits = None
        for lp in logs:
            txt = open(lp, errors="ignore").read()
            retries += txt.count("Increasing integrator accuracy")
            failed += txt.count("failed. Energy conserved up to")
            for m in re.finditer(r"Number of times inside rmin:\s*(\d+)", txt):
                rmin_hits = (rmin_hits or 0) + int(m.group(1))
            for m in re.finditer(r"Number of times outside rmax:\s*(\d+)", txt):
                rmax_hits = (rmax_hits or 0) + int(m.group(1))
        info["n_chunk_logs"] = len(logs)
        info["orb_retries"] = retries
        info["orb_failed"] = failed
        info["rmin_hits"] = rmin_hits
        info["rmax_hits"] = rmax_hits
        # Check files present
        info["has_qgrid"] = any(os.path.exists(os.path.join(dat, f)) for f in ("orblib_qgrid.dat", "orblib_qgrid.dat.bz2"))
        info["has_losvd"] = any(os.path.exists(os.path.join(dat, f)) for f in ("orblib_losvd_hist.dat", "orblib_losvd_hist.dat.bz2"))
        info["has_pm"] = any(os.path.exists(os.path.join(dat, f)) for f in ("orblib_pm_hist.dat", "orblib_pm_hist.dat.bz2"))
        info["has_interp_v3"] = os.path.exists(os.path.join(orb_dir, "interpolgrid_v3"))
    return info


def audit_table():
    t = Table.read(f"{OUT}/all_models.ecsv")
    done = t[t["all_done"]]
    print(f"\n=== 2. ALL_MODELS OVERVIEW: total={len(t)}, orblib_done={int(np.sum(t['orblib_done']))}, all_done={len(done)} ===")
    for it in sorted(set(t["which_iter"])):
        sub = t[t["which_iter"] == it]
        dsub = sub[sub["all_done"]]
        if len(dsub) > 0:
            kc = np.asarray(dsub["kinchi2"], dtype=float)
            c2 = np.asarray(dsub["chi2"], dtype=float)
            print(
                f"  iter {int(it):2d}: rows={len(sub):2d}, done={len(dsub):2d} | "
                f"kinchi2 min={kc.min():9.1f} med={np.median(kc):9.1f} max={kc.max():9.1f} | "
                f"mass_chi2 med={np.median(c2 - kc):8.1f}"
            )
        else:
            print(f"  iter {int(it):2d}: rows={len(sub):2d}, done=0")

    print("\n=== 3. ALL ITER 6 (TURBO V3) MODELS ===")
    sub6 = t[t["which_iter"] == 6]
    rows6 = []
    for r in sub6:
        d = str(r["directory"]).strip()
        m_dir = os.path.join(OUT, "models", d)
        fi = _inspect_model_files(m_dir) if d and os.path.isdir(m_dir) else {}
        kc = float(r["kinchi2"]) if r["all_done"] else float("nan")
        c2 = float(r["chi2"]) if r["all_done"] else float("nan")
        rec = {
            "directory": d,
            "all_done": bool(r["all_done"]),
            "kinchi2": kc,
            "chi2": c2,
            "chi2_mass": c2 - kc,
            "m-bh": float(r["m-bh"]),
            "mscale-sbh": float(r["mscale-sbh"]),
            "rscale-sbh": float(r["rscale-sbh"]),
            "q-stars": float(r["q-stars"]),
            "p-stars": float(r["p-stars"]),
            "u-stars": float(r["u-stars"]),
            "ml": float(r["ml"]),
            **fi,
        }
        rows6.append(rec)
        wstr = (
            f"w_sum={fi['w_sum']:.6f} min={fi['w_min']:.1e} max={fi['w_max']:.4f} "
            f"nnz={fi['w_nnz']}/{fi['n_orbs']} Neff={fi['w_eff_n']:.0f} nan={fi['w_nan']}"
            if "w_sum" in fi else "NO_WEIGHTS"
        )
        ostr = f"ret={fi.get('orb_retries',-1)} fail={fi.get('orb_failed',-1)} v3grid={fi.get('has_interp_v3', False)}"
        print(
            f"  {d:24s} | done={int(rec['all_done'])} | kin={kc:9.1f} mass={c2-kc:8.1f} | "
            f"BH={rec['m-bh']:7.0f} sbh={rec['mscale-sbh']:.2f}/{rec['rscale-sbh']:.2f} q={rec['q-stars']:.3f} Ups={rec['ml']:.3f} | "
            f"{wstr} | {ostr}"
        )

    print("\n=== 4. TOP 5 LEGACY MODELS (iter <= 5) FOR COMPARISON ===")
    leg = done[done["which_iter"] <= 5]
    rows_leg = []
    for i in np.argsort(leg["kinchi2"])[:5]:
        r = leg[i]
        d = str(r["directory"]).strip()
        m_dir = os.path.join(OUT, "models", d)
        fi = _inspect_model_files(m_dir)
        kc, c2 = float(r["kinchi2"]), float(r["chi2"])
        rec = {
            "directory": d,
            "which_iter": int(r["which_iter"]),
            "kinchi2": kc,
            "chi2": c2,
            "chi2_mass": c2 - kc,
            "m-bh": float(r["m-bh"]),
            "mscale-sbh": float(r["mscale-sbh"]),
            "rscale-sbh": float(r["rscale-sbh"]),
            "q-stars": float(r["q-stars"]),
            "p-stars": float(r["p-stars"]),
            "u-stars": float(r["u-stars"]),
            "ml": float(r["ml"]),
            **fi,
        }
        rows_leg.append(rec)
        wstr = (
            f"w_sum={fi['w_sum']:.6f} min={fi['w_min']:.1e} max={fi['w_max']:.4f} "
            f"nnz={fi['w_nnz']}/{fi['n_orbs']} Neff={fi['w_eff_n']:.0f} nan={fi['w_nan']}"
        )
        ostr = f"ret={fi.get('orb_retries',-1)} fail={fi.get('orb_failed',-1)} v3grid={fi.get('has_interp_v3', False)}"
        print(
            f"  {d:24s} | it={rec['which_iter']} | kin={kc:9.1f} mass={c2-kc:8.1f} | "
            f"BH={rec['m-bh']:7.0f} sbh={rec['mscale-sbh']:.2f}/{rec['rscale-sbh']:.2f} q={rec['q-stars']:.3f} Ups={rec['ml']:.3f} | "
            f"{wstr} | {ostr}"
        )

    # Check KKT & solver logs from dynamite.log / dr4grid_bape_n11_r3.log
    print("\n=== 5. CHECKING NNLS KKT / CONVERGENCE LOGS FOR ITER 6 ===")
    for m_rel in [r["directory"] for r in rows6 if r["all_done"]]:
        m_dir = os.path.join(OUT, "models", m_rel)
        print(f"  {m_rel}: files={sorted(os.listdir(m_dir))}")
        break  # show one directory's file layout

    os.makedirs(AUDIT_DIR, exist_ok=True)
    with open(f"{AUDIT_DIR}/part1_table_audit.json", "w") as f:
        json.dump({"iter6": rows6, "top5_legacy": rows_leg}, f, indent=2)


if __name__ == "__main__":
    audit_configs()
    audit_table()
