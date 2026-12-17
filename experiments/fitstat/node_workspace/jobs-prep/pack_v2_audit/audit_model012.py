#!/usr/bin/env python3
"""Extract exact per-bin / per-cell residuals of best model 012_002 for LVM, RVS, MUSE.

Strictly read-only against $W/dr4std/grid/NGC5139_output/.
Stages decompressed orblib files into $W/tmp/pack_v2_audit/stage/ and cleans up on exit.

Inputs:
  - $W/dr4std/grid/config_turbo_v3.yaml
  - $W/dr4std/grid/NGC5139_output/models/orblib_012_002/ml02.91/orbit_weights.ecsv
Outputs:
  - $W/tmp/pack_v2_audit/model012_residuals.npz
  - $W/tmp/pack_v2_audit/model012_summary.json
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml
from astropy.table import Table

logging.disable(logging.WARNING)

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
sys.path.insert(0, str(W / "dynamite-turbo"))

GRID = W / "dr4std" / "grid"
OUT = GRID / "NGC5139_output"
OUTDIR = W / "tmp" / "pack_v2_audit"
STAGE = OUTDIR / "stage"


def stage_model(rel_dir: str, tag: str) -> tuple[Path, Path]:
    orb_name, ml_name = rel_dir.strip("/").split("/")
    src_orb = OUT / "models" / orb_name
    src_dat = src_orb / "datfil"

    stage_root = STAGE / tag
    if stage_root.exists():
        shutil.rmtree(stage_root)
    dst_out = stage_root / "NGC5139_output"
    dst_orb = dst_out / "models" / orb_name
    dst_dat = dst_orb / "datfil"
    dst_dat.mkdir(parents=True, exist_ok=True)
    (dst_orb / ml_name).mkdir(parents=True, exist_ok=True)

    shutil.copy2(OUT / "all_models.ecsv", dst_out / "all_models.ecsv")
    if (src_orb / "infil").exists():
        os.symlink(src_orb / "infil", dst_orb / "infil")
    for fn in os.listdir(src_dat):
        if fn.endswith((".dat", ".dat.bz2")):
            continue
        os.symlink(src_dat / fn, dst_dat / fn)
    shutil.copy2(
        src_orb / ml_name / "orbit_weights.ecsv",
        dst_orb / ml_name / "orbit_weights.ecsv",
    )

    targets = [
        "orblib_qgrid.dat",
        "orblib_losvd_hist.dat",
        "orblib_pm_hist.dat",
        "orblibbox_qgrid.dat",
        "orblibbox_losvd_hist.dat",
        "orblibbox_pm_hist.dat",
    ]

    def _prep(fname: str) -> None:
        raw_p = src_dat / fname
        bz_p = src_dat / f"{fname}.bz2"
        dst_p = dst_dat / fname
        if raw_p.exists():
            os.symlink(raw_p, dst_p)
        elif bz_p.exists():
            lbzip2 = "/nexus/posix0/MIA-astro-env/nneum/pesmith/ENV_mkl/bin/lbzip2"
            cmd = [lbzip2, "-dc", "-n", "4", str(bz_p)] if os.path.exists(lbzip2) else ["bzip2", "-dc", str(bz_p)]
            with open(dst_p, "wb") as fout:
                subprocess.run(cmd, stdout=fout, check=True)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_prep, targets))
    print(f"Staged {rel_dir} in {time.perf_counter() - t0:.1f}s", flush=True)
    return stage_root, dst_out


def write_cfg(dst_out: Path, cfg_path: Path) -> None:
    with open(GRID / "config_turbo_v3.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["io_settings"]["output_directory"] = str(dst_out) + "/"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def moments_1d(v: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_pos = np.clip(y, 0.0, None)
    s = y_pos.sum(axis=1)
    p = y_pos / np.where(s > 0, s, 1.0)[:, None]
    mu = p @ v
    var = np.sum(p * (v[None, :] - mu[:, None]) ** 2, axis=1)
    return mu, np.sqrt(np.clip(var, 0.0, None))


def main() -> None:
    import dynamite as dyn
    from dynamite import weight_solvers as ws_mod

    OUTDIR.mkdir(parents=True, exist_ok=True)
    tbl = Table.read(OUT / "all_models.ecsv")
    dir_to_row = {str(r["directory"]).strip(): i for i, r in enumerate(tbl)}
    rel = "orblib_012_002/ml02.91/"
    idx = dir_to_row[rel]

    stage_root, dst_out = stage_model(rel, "m1202_los")
    try:
        cfg_p = stage_root / "cfg.yaml"
        write_cfg(dst_out, cfg_p)
        w = np.asarray(
            Table.read(OUT / "models" / rel / "orbit_weights.ecsv")["weights"],
            dtype=np.float64,
        )

        c = dyn.config_reader.Configuration(
            str(cfg_p), reset_logging=False, reset_existing_output=False
        )
        stars = c.system.get_unique_triaxial_visible_component()
        m = c.all_models.get_model_from_row(idx)
        orblib = dyn.orblib.LegacyOrbitLibrary(
            config=c, mod_dir=m.directory_noml, parset=m.parset
        )
        ws = ws_mod.NNLS(config=c, model=m)

        captured: dict[str, dict[str, np.ndarray]] = {}
        orig_prep = ws._prepare_kinematic_block

        def _wrapped_prep(kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=0):
            obs_k, err_k, orb_k = orig_prep(
                kins, orb_veldist, obs_tuple, prj_mass_slice, ap0=ap0
            )
            kname = kins.name
            if type(kins).__name__ != "ProperMotions":
                y_all = np.asarray(orb_veldist.y, dtype=np.float64)
                n_o, n_v, n_ap_g = y_all.shape
                mod_1d = (w @ y_all.reshape(n_o, -1)).reshape(n_v, n_ap_g).T
                obs_flat = np.asarray(obs_k, dtype=np.float64).ravel()
                err_flat = np.asarray(err_k, dtype=np.float64).ravel()
                mod_obs = w @ np.asarray(orb_k, dtype=np.float64).reshape(n_o, -1)
                z_vec = np.zeros_like(obs_flat)
                np.divide(mod_obs - obs_flat, err_flat, out=z_vec, where=err_flat != 0.0)
                captured[kname] = {
                    "obs_k": obs_flat,
                    "err_k": err_flat,
                    "mod_k": mod_obs,
                    "z_k": z_vec,
                    "mod_1d": mod_1d,
                    "vgrid": np.asarray(orb_veldist.x, dtype=np.float64),
                    "prj_mass": np.asarray(prj_mass_slice, dtype=np.float64),
                }
            return obs_k, err_k, orb_k

        ws._prepare_kinematic_block = _wrapped_prep
        gp = ws.construct_gram_and_rhs_blockwise(orblib, rhs_only=True, chi2_w=w)
        chi2_by_tag = {str(k): float(v) for k, v in (gp.chi2_by_tag or {}).items()}
        print("chi2_by_tag:", chi2_by_tag, flush=True)

        arrays: dict[str, np.ndarray] = {}
        summary: dict[str, object] = {"chi2_by_tag": chi2_by_tag}

        for k in stars.kinematic_data:
            kn = k.name
            if kn not in captured:
                continue
            cap = captured[kn]
            v_c = cap["vgrid"]
            mu_m, sig_m = moments_1d(v_c, cap["mod_1d"])
            arrays[f"{kn}_obs_k"] = cap["obs_k"]
            arrays[f"{kn}_err_k"] = cap["err_k"]
            arrays[f"{kn}_mod_k"] = cap["mod_k"]
            arrays[f"{kn}_z_k"] = cap["z_k"]
            arrays[f"{kn}_mod_1d"] = cap["mod_1d"]
            arrays[f"{kn}_vgrid"] = v_c
            arrays[f"{kn}_prj_mass"] = cap["prj_mass"]
            arrays[f"{kn}_mu_mod"] = mu_m
            arrays[f"{kn}_sig_mod"] = sig_m

            if type(k).__name__ == "GaussHermite":
                v_d = np.asarray(k.data["v"], dtype=float)
                dv_d = np.asarray(k.data["dv"], dtype=float)
                sig_d = np.asarray(k.data["sigma"], dtype=float)
                arrays[f"{kn}_v_data"] = v_d
                arrays[f"{kn}_dv_data"] = dv_d
                arrays[f"{kn}_sig_data"] = sig_d
                # DYNAMITE GH rows at number_GH=2: (n_ap, 2) interleaved per aperture or (2, n_ap)?
                # Check via chi2_by_tag; store both raw z_k and per-aperture sum
                n_ap_gh = len(v_d)
                z_mat = cap["z_k"].reshape(n_ap_gh, -1)
                chi2_h1 = float(np.sum(z_mat[:, 0] ** 2)) if z_mat.shape[1] >= 1 else np.nan
                chi2_h2 = float(np.sum(z_mat[:, 1] ** 2)) if z_mat.shape[1] >= 2 else np.nan
                summary[kn] = {
                    "n_bins": len(v_d),
                    "chi2_total_rows": float(np.sum(cap["z_k"] ** 2)),
                    "chi2_row0": chi2_h1,
                    "chi2_row1": chi2_h2,
                    "rms_dv_kms": float(np.sqrt(np.mean((v_d - mu_m) ** 2))),
                    "med_dv_err_kms": float(np.median(dv_d)),
                    "chi2_v_direct": float(np.sum(((v_d - mu_m) / dv_d) ** 2)),
                }
            else:
                losvd_d = np.asarray(k.data["losvd"], dtype=float)
                dlosvd_d = np.asarray(k.data["dlosvd"], dtype=float)
                n_ap, n_vb = losvd_d.shape
                z_mat = cap["z_k"].reshape(n_ap, n_vb)
                chi2_cell = z_mat ** 2
                chi2_bin = chi2_cell.sum(axis=1)
                vcent = np.asarray(k.data.meta["vcent"], dtype=float)
                mu_d, sig_d = moments_1d(vcent, losvd_d)
                arrays[f"{kn}_losvd_data"] = losvd_d
                arrays[f"{kn}_dlosvd_data"] = dlosvd_d
                arrays[f"{kn}_vcent"] = vcent
                arrays[f"{kn}_chi2_cell"] = chi2_cell
                arrays[f"{kn}_chi2_bin"] = chi2_bin
                arrays[f"{kn}_mu_data"] = mu_d
                arrays[f"{kn}_sig_data"] = sig_d
                # Core vs tail decomposition: |v - mu_d| <= 2*sig_d vs > 2*sig_d
                core = np.abs(vcent[None, :] - mu_d[:, None]) <= 2.0 * sig_d[:, None]
                summary[kn] = {
                    "n_bins": n_ap,
                    "n_vbins": n_vb,
                    "n_cells": int(n_ap * n_vb),
                    "chi2_total": float(chi2_cell.sum()),
                    "chi2_per_cell": float(chi2_cell.mean()),
                    "chi2_core": float(chi2_cell[core].sum()),
                    "n_core_cells": int(core.sum()),
                    "chi2_core_per_cell": float(chi2_cell[core].mean()),
                    "chi2_tail": float(chi2_cell[~core].sum()),
                    "n_tail_cells": int((~core).sum()),
                    "chi2_tail_per_cell": float(chi2_cell[~core].mean()),
                    "chi2_bin_quantiles": [float(x) for x in np.percentile(chi2_bin, [0, 25, 50, 75, 90, 100])],
                    "rms_dmu_kms": float(np.sqrt(np.mean((mu_d - mu_m) ** 2))),
                    "rms_dsig_kms": float(np.sqrt(np.mean((sig_d - sig_m) ** 2))),
                }

        np.savez_compressed(OUTDIR / "model012_residuals.npz", **arrays)
        with open(OUTDIR / "model012_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("WROTE model012_residuals.npz and model012_summary.json", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


if __name__ == "__main__":
    main()
