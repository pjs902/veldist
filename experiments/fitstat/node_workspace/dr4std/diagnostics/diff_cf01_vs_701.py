#!/usr/bin/env python3
"""Forensic per-dataset and radial-ring diff: cf01_mbh_100 (M_BH=100, kinchi2=549,183)
vs 007_001 (M_BH=12,287, kinchi2=554,663) at IDENTICAL (fM, fr, q, p, u, ml).

Directly tests Hypothesis A (real inner-core R<30" kinematic preference for cored sBH)
vs Hypothesis B (outer R>50" chaotic box-orbit scattering by the central point mass).

Strictly read-only against live NGC5139_output/ and counterfactuals/batch_d5494/.
Auto-cleans decompressed .dat staging files on exit.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import numpy as np
import yaml
from astropy.table import Table

W = "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"
sys.path.insert(0, f"{W}/dynamite-turbo")

WORK = f"{W}/dr4std/diag_cf01_vs_701"
STAGE = f"{WORK}/stage"


def _stage(src_out: str, cfg_src: str, rel_dir: str, tag: str) -> tuple[str, str, int]:
    orb_name, ml_name = rel_dir.strip("/").split("/")
    src_orb = os.path.join(src_out, "models", orb_name)
    src_dat = os.path.join(src_orb, "datfil")

    st = os.path.join(STAGE, tag)
    if os.path.exists(st):
        shutil.rmtree(st)
    dst_out = os.path.join(st, "NGC5139_output")
    dst_orb = os.path.join(dst_out, "models", orb_name)
    dst_dat = os.path.join(dst_orb, "datfil")
    os.makedirs(dst_dat, exist_ok=True)
    os.makedirs(os.path.join(dst_orb, ml_name), exist_ok=True)

    ecsv = os.path.join(src_out, "all_models.ecsv")
    shutil.copy2(ecsv, os.path.join(dst_out, "all_models.ecsv"))
    t = Table.read(ecsv)
    row_idx = [i for i, r in enumerate(t) if str(r["directory"]).strip() == rel_dir][0]

    if os.path.exists(os.path.join(src_orb, "infil")):
        os.symlink(os.path.join(src_orb, "infil"), os.path.join(dst_orb, "infil"))
    for fn in os.listdir(src_dat):
        if fn.endswith(".dat") or fn.endswith(".dat.bz2"):
            continue
        os.symlink(os.path.join(src_dat, fn), os.path.join(dst_dat, fn))
    shutil.copy2(
        os.path.join(src_orb, ml_name, "orbit_weights.ecsv"),
        os.path.join(dst_orb, ml_name, "orbit_weights.ecsv"),
    )

    targets = [
        "orblib_qgrid.dat", "orblib_losvd_hist.dat", "orblib_pm_hist.dat",
        "orblibbox_qgrid.dat", "orblibbox_losvd_hist.dat", "orblibbox_pm_hist.dat",
    ]
    def _prep(fn: str):
        raw_p = os.path.join(src_dat, fn)
        bz_p = raw_p + ".bz2"
        dst_p = os.path.join(dst_dat, fn)
        if os.path.exists(raw_p):
            os.symlink(raw_p, dst_p)
        elif os.path.exists(bz_p):
            with open(dst_p, "wb") as fout:
                subprocess.run(["bzip2", "-dc", bz_p], stdout=fout, check=True)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_prep, targets))

    cfg = yaml.safe_load(open(cfg_src))
    cfg["io_settings"]["output_directory"] = dst_out + "/"
    cfg_p = os.path.join(st, "config.yaml")
    with open(cfg_p, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"  [{tag}] Staged {rel_dir} in {time.perf_counter()-t0:.1f}s", flush=True)
    return st, cfg_p, row_idx


def _eval_model(src_out: str, cfg_src: str, rel_dir: str, tag: str) -> dict:
    import dynamite as dyn
    from dynamite import weight_solvers as ws_mod

    st, cfg_p, row_idx = _stage(src_out, cfg_src, rel_dir, tag)
    try:
        c = dyn.config_reader.Configuration(cfg_p, reset_logging=False, reset_existing_output=False)
        stars = c.system.get_unique_triaxial_visible_component()
        m = c.all_models.get_model_from_row(row_idx)
        w = np.asarray(
            Table.read(os.path.join(src_out, "models", rel_dir, "orbit_weights.ecsv"))["weights"],
            dtype=np.float64,
        )
        w32 = w.astype(np.float32)
        orblib = dyn.orblib.LegacyOrbitLibrary(config=c, mod_dir=m.directory_noml, parset=m.parset)
        ws = ws_mod.NNLS(config=c, model=m)

        # Capture per-aperture chi2 AND model 2D histograms for hst_pm and gaia_pm
        per_ap_chi2 = {}
        mod_hst_chunks = []
        vgrid_hst = None

        orig_prep = ws._prepare_kinematic_block

        def _obs_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=0):
            obs_k, err_k, orb_k = orig_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=ap0)
            kname = kins.name
            if type(kins).__name__ == "ProperMotions":
                # orb_k: (n_orbs, ...), orb_k.reshape(n_o, -1) -> (n_o, n_rows)
                # obs_k, err_k: (n_rows,) ordered as (n_ap_g, n_cons_ap)
                y_grp = np.asarray(orb_veldist.y, dtype=np.float32)
                n_o, n_vx, n_vy, n_ap_g = y_grp.shape
                w_k = w.astype(orb_k.dtype, copy=False)
                pred = (w_k @ orb_k.reshape(n_o, -1)).astype(np.float64)
                obs_f = np.asarray(obs_k, dtype=np.float64)
                err_f = np.asarray(err_k, dtype=np.float64)
                res2 = np.zeros_like(obs_f, dtype=np.float64)
                np.divide((pred - obs_f) ** 2, err_f ** 2, out=res2, where=err_f != 0)
                if res2.size % n_ap_g == 0:
                    n_cons_ap = res2.size // n_ap_g
                    ap_c2 = res2.reshape(n_ap_g, n_cons_ap).sum(axis=1)
                    per_ap_chi2.setdefault(kname, []).append((ap0, ap_c2))
                if kname == "hst_pm":
                    nonlocal vgrid_hst
                    mod_flat = w32 @ y_grp.reshape(n_o, -1)
                    mod_grp = np.moveaxis(mod_flat.reshape(n_vx, n_vy, n_ap_g), 2, 0).astype(np.float64)
                    mod_hst_chunks.append((ap0, mod_grp))
                    if vgrid_hst is None:
                        vx = np.asarray(orb_veldist.x[0], dtype=float) if isinstance(orb_veldist.x, (list, tuple)) else np.asarray(orb_veldist.vx, dtype=float)
                        vy = np.asarray(orb_veldist.x[1], dtype=float) if isinstance(orb_veldist.x, (list, tuple)) else np.asarray(orb_veldist.vy, dtype=float)
                        vgrid_hst = (vx, vy)
            return obs_k, err_k, orb_k

        ws._prepare_kinematic_block = _obs_prep
        gp = ws.construct_gram_and_rhs_blockwise(orblib, rhs_only=True, chi2_w=w)
        chi2_by_tag = {str(k): float(v) for k, v in (gp.chi2_by_tag or {}).items()}
        chi2_by_tag["total_mass_row0"] = float((float(gp.row0_vec @ w) - float(gp.b0)) ** 2)

        # Verify per_ap_chi2 matches chi2_by_tag['set1/'] (HST PM)
        hst_k = [k for k in stars.kinematic_data if k.name == "hst_pm"][0]
        r_hst = np.hypot(np.asarray(hst_k.data["xbin"], float), np.asarray(hst_k.data["ybin"], float))
        ap_c2_hst = np.concatenate([z[1] for z in sorted(per_ap_chi2["hst_pm"], key=lambda z: z[0])])

        # Radial HST PM dispersion & chi2 rings
        mod_2d = np.concatenate([z[1] for z in sorted(mod_hst_chunks, key=lambda z: z[0])], axis=0)
        vx_c, vy_c = vgrid_hst
        obs_2d = np.asarray(hst_k.data["PM_2dhist"], float)
        if obs_2d.shape[0] != len(r_hst):
            obs_2d = np.moveaxis(obs_2d, -1, 0)
        vxr = float(np.asarray(hst_k.data["vxrange"]).ravel()[0])
        vyr = float(np.asarray(hst_k.data["vyrange"]).ravel()[0])
        vxd = 0.5 * (np.linspace(-vxr, vxr, obs_2d.shape[1] + 1)[:-1] + np.linspace(-vxr, vxr, obs_2d.shape[1] + 1)[1:])
        vyd = 0.5 * (np.linspace(-vyr, vyr, obs_2d.shape[2] + 1)[:-1] + np.linspace(-vyr, vyr, obs_2d.shape[2] + 1)[1:])

        def _s2d(vx, vy, h2d):
            h = np.clip(h2d, 0.0, None)
            hx = h.sum(axis=2); px = hx / np.maximum(hx.sum(axis=1, keepdims=True), 1e-30)
            hy = h.sum(axis=1); py = hy / np.maximum(hy.sum(axis=1, keepdims=True), 1e-30)
            mx = np.sum(px * vx[None, :], axis=1); sx = np.sqrt(np.maximum(np.sum(px * (vx[None, :] - mx[:, None])**2, axis=1), 0.0))
            my = np.sum(py * vy[None, :], axis=1); sy = np.sqrt(np.maximum(np.sum(py * (vy[None, :] - my[:, None])**2, axis=1), 0.0))
            return np.sqrt(0.5 * (sx**2 + sy**2))

        s_mod = _s2d(vx_c, vy_c, mod_2d)
        s_dat = _s2d(vxd, vyd, obs_2d)

        rings = [(0, 15), (15, 30), (30, 50), (50, 100), (100, 200), (200, 320), (320, 400)]
        hst_rings = []
        for a, b in rings:
            mk = (r_hst >= a) & (r_hst < b)
            hst_rings.append({
                "r0": a, "r1": b, "n": int(mk.sum()),
                "chi2": float(ap_c2_hst[mk].sum()),
                "med_s2d_data": float(np.median(s_dat[mk])),
                "med_s2d_mod": float(np.median(s_mod[mk])),
            })

        # Orbit family weights (interlaced +L/-L tubes = first 30,000, box = last 15,000)
        n_box = len(w) // 3
        orb_fracs = {
            "tubes": float(w[:2 * n_box].sum()),
            "tube_pos": float(w[0:2 * n_box:2].sum()),
            "tube_neg": float(w[1:2 * n_box:2].sum()),
            "boxes": float(w[2 * n_box:].sum()),
            "n_nonzero_total": int((w > 1e-12).sum()),
            "n_nonzero_boxes": int((w[2 * n_box:] > 1e-12).sum()),
        }

        # Check intrinsic mass residuals
        im_obs = np.asarray(ws.intrinsic_masses, float).ravel()
        orb_im = np.reshape(orblib.intrinsic_masses, (orblib.n_orbs, -1))
        im_mod = w @ orb_im
        core_mk = im_obs > 1e-4 * im_obs.max()
        im_rel_core = np.abs(im_mod[core_mk] - im_obs[core_mk]) / im_obs[core_mk]

        # Check projected mass chi2
        n_int = im_obs.size
        pm_chi2 = float(np.sum((gp.A_mass[n_int:] @ w - gp.b_mass[n_int:]) ** 2))

        out = {
            "tag": tag,
            "chi2_by_tag": chi2_by_tag,
            "hst_ap_chi2_sum": float(ap_c2_hst.sum()),
            "hst_rings": hst_rings,
            "orb_fracs": orb_fracs,
            "im_core_med_rel": float(np.median(im_rel_core)),
            "im_core_p95_rel": float(np.percentile(im_rel_core, 95)),
            "pm_chi2": pm_chi2,
        }
        del orblib, ws, c
        gc.collect()
        return out
    finally:
        shutil.rmtree(st, ignore_errors=True)


def main():
    logging.disable(logging.WARNING)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(STAGE, exist_ok=True)

    res = {}
    res["007_001_mbh12k"] = _eval_model(
        f"{W}/dr4std/grid/NGC5139_output",
        f"{W}/dr4std/grid/config_turbo_v3.yaml",
        "orblib_007_001/ml02.91/",
        "m701",
    )
    res["cf01_mbh100"] = _eval_model(
        f"{W}/dr4std/counterfactuals/batch_d5494/NGC5139_output",
        f"{W}/dr4std/counterfactuals/batch_d5494/config_cf.yaml",
        "orblib_000_000/ml02.91/",
        "cf01",
    )
    out_p = f"{WORK}/diff_cf01_vs_701.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)

    a = res["007_001_mbh12k"]
    b = res["cf01_mbh100"]
    print("\n=== PER-DATASET CHI2 DIFF (cf01_mbh100 MINUS 007_001_mbh12k) ===", flush=True)
    names = {"intrinsic/": "intrinsic_mass", "set0/": "MUSE", "set1/": "HST_PM", "set2/": "LVM", "set3/": "Gaia_PM", "set4/": "Gaia_RVS"}
    for k, label in names.items():
        va, vb = a["chi2_by_tag"][k], b["chi2_by_tag"][k]
        print(f"  {label:16s}: 12k={va:9.1f}  100={vb:9.1f}  delta={vb-va:+9.1f}", flush=True)
    print(f"  proj_mass_chi2  : 12k={a['pm_chi2']:9.1f}  100={b['pm_chi2']:9.1f}  delta={b['pm_chi2']-a['pm_chi2']:+9.1f}", flush=True)
    print(f"  HST ap_sum check: 12k={a['hst_ap_chi2_sum']:.1f} (vs {a['chi2_by_tag']['set1/']:.1f}), 100={b['hst_ap_chi2_sum']:.1f} (vs {b['chi2_by_tag']['set1/']:.1f})", flush=True)

    print("\n=== HST PM RADIAL RING DIFF (cf01_mbh100 MINUS 007_001_mbh12k) ===", flush=True)
    for ra, rb in zip(a["hst_rings"], b["hst_rings"]):
        print(
            f"  R={ra['r0']:3d}-{ra['r1']:3d}\" (n={ra['n']:3d}): "
            f"d_chi2={rb['chi2']-ra['chi2']:+8.1f} ({(rb['chi2']-ra['chi2'])/ra['n']:+6.2f}/bin) | "
            f"sig_data={ra['med_s2d_data']:5.2f}  sig_12k={ra['med_s2d_mod']:5.2f}  sig_100={rb['med_s2d_mod']:5.2f}",
            flush=True,
        )
    print("\n=== ORBIT FAMILIES & MASS RESIDUALS ===", flush=True)
    print("  12k:", a["orb_fracs"], "im_core_med/p95=", round(a["im_core_med_rel"], 5), round(a["im_core_p95_rel"], 5), flush=True)
    print("  100:", b["orb_fracs"], "im_core_med/p95=", round(b["im_core_med_rel"], 5), round(b["im_core_p95_rel"], 5), flush=True)
    print("DONE.", flush=True)


if __name__ == "__main__":
    main()
