#!/usr/bin/env python3
"""Run p1_7set_v2 4-dataset proper-motion holdout solves and update 4-octant R < 3" dispersions.

Runs on the certified p1_7set_v2 reference orbit library (ref_flat_3d row 1: flag_bh300_ml230)
for four matched kinematic subsets:
  - joint  : veldist + hst_pm + gaia_pm + rvs
  - nohst  : veldist + gaia_pm + rvs
  - nogaia : veldist + hst_pm + rvs
  - los    : veldist + rvs
Writes dr4std/p1_v2/extracted/holdout_hists_p1_v2.npz and updates orbit_summaries_all_v2.json
with exact 4-octant symmetrized projected R < 3" LOS dispersions (plus a continuous ray-integrated
cross-check along the LOS).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from astropy.table import Table
from scipy.interpolate import RegularGridInterpolator

W = Path(os.environ.get("W", "/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat"))
P1V2 = W / "dr4std/p1_v2"
ROOT = P1V2 / "grid_7set_v2"
PACK = P1V2 / "pack_p1_7set_v2"
OUT = P1V2 / "extracted"

for _p in (str(W / "dynamite-prod"), str(W / "dynamite_analysis-prod"), str(W / "veldist/src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _setup_env(cores: int) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(min(16, cores))
    os.environ["MKL_NUM_THREADS"] = str(min(16, cores))
    os.environ["MKL_DYNAMIC"] = "FALSE"
    os.environ["DYN_MF_WSEQP_NO_MMAP"] = "1"


def _run_holdout(cores: int) -> None:
    import dynamite as dyn

    bdir = ROOT / "ref_flat_3d"
    row_idx = 1  # flag_bh300_ml230
    base_cfg = yaml.safe_load((bdir / "config.yaml").read_text())
    c_full = dyn.config_reader.Configuration(
        str(bdir / "config.yaml"), reset_logging=True, user_logfile=False, reset_existing_output=False
    )
    m_full = c_full.all_models.get_model_from_row(row_idx)
    mod_src = Path(m_full.directory_noml)
    ml_src = Path(m_full.directory)
    orblib_full = dyn.orblib.LegacyOrbitLibrary(config=c_full, mod_dir=str(mod_src) + "/", parset=m_full.parset)
    kins_full = c_full.system.get_unique_triaxial_visible_component().kinematic_data

    # Extract observed data/errors for hst_pm and gaia_pm
    save: dict[str, Any] = {}
    for s in ("hst_pm", "gaia_pm"):
        ki = next(i for i, k in enumerate(kins_full) if str(k.name) == s)
        kobj = kins_full[ki]
        save[f"{s}|data"] = np.asarray(kobj.data["PM_2dhist"], dtype=np.float64)
        save[f"{s}|err"] = np.asarray(kobj.data["PM_2dhist_sigma"], dtype=np.float64)

    hold_root = OUT / "holdout_work_v2"
    variants = {
        "joint": ("veldist", "hst_pm", "gaia_pm", "rvs"),
        "nohst": ("veldist", "gaia_pm", "rvs"),
        "nogaia": ("veldist", "hst_pm", "rvs"),
        "los": ("veldist", "rvs"),
    }

    hold_weights: dict[str, np.ndarray] = {}
    for tag, keep_sets in variants.items():
        t0 = time.perf_counter()
        vdir = hold_root / tag
        out_v = vdir / "NGC5139_output"
        mod_v = out_v / "models" / mod_src.name
        ml_v = mod_v / ml_src.name
        wf_cached = vdir / "weights.npy"
        if wf_cached.exists():
            wv = np.asarray(np.load(wf_cached), dtype=np.float64)
            if np.isfinite(wv).all() and wv.sum() > 0.5:
                hold_weights[tag] = wv
                print(f"[holdout] {tag}: reused cached weights (sum={wv.sum():.4f})", flush=True)
                continue
        if vdir.exists():
            shutil.rmtree(vdir)
        ml_v.mkdir(parents=True, exist_ok=True)
        ma_src = bdir / "NGC5139_output/mass_aper.ecsv"
        if ma_src.exists():
            os.symlink(ma_src, out_v / "mass_aper.ecsv")
        dat_v = mod_v / "datfil"
        dat_v.mkdir(parents=True, exist_ok=True)
        for mf in (mod_src / "datfil").glob("mass_*"):
            dst = dat_v / mf.name
            if not dst.exists():
                os.symlink(mf, dst)

        vc = yaml.safe_load(yaml.safe_dump(base_cfg, sort_keys=False))
        vc["io_settings"]["output_directory"] = str(out_v) + "/"
        vc["multiprocessing_settings"]["orblib_mkl_threads"] = min(16, int(cores))
        vc["multiprocessing_settings"]["total_cores"] = int(cores)
        zero_dir = vdir / "zero_cov"
        zero_dir.mkdir(parents=True, exist_ok=True)
        for kname, kcfg in vc["system_components"]["stars"]["kinematics"].items():
            if kname not in keep_sets and "cov_file" in kcfg:
                orig_cov = Path(kcfg["cov_file"])
                if not orig_cov.is_absolute():
                    orig_cov = PACK / orig_cov
                z_cov = zero_dir / f"zero_{kname}.npz"
                with np.load(orig_cov) as cz:
                    np.savez(z_cov, Lt=np.zeros_like(cz["Lt"]), target=np.zeros_like(cz["target"]))
                kcfg["cov_file"] = str(z_cov)
        vcfg = vdir / "config.yaml"
        vcfg.write_text(yaml.safe_dump(vc, sort_keys=False))

        tbl = Table.read(bdir / "NGC5139_output/all_models.ecsv")[row_idx : row_idx + 1]
        tbl["orblib_done"] = False
        tbl["weights_done"] = False
        tbl["all_done"] = False
        tbl.write(out_v / "all_models.ecsv", format="ascii.ecsv", overwrite=True)

        cv = dyn.config_reader.Configuration(str(vcfg), reset_logging=True, user_logfile=False, reset_existing_output=False)
        mv = cv.all_models.get_model_from_row(0)
        mv.get_weights(orblib=orblib_full)
        wv = np.asarray(mv.weights, dtype=np.float64)
        if not (np.isfinite(wv).all() and wv.sum() > 0.5):
            msg = f"Holdout {tag} solve failed: sum={wv.sum()}, kinchi2={mv.kinchi2}"
            raise RuntimeError(msg)
        np.save(wf_cached, wv)
        hold_weights[tag] = wv
        print(
            f"[holdout] {tag:6s}: sum={wv.sum():.4f}, nnz={(wv > 0).sum()}, kinchi2={mv.kinchi2:.1f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    ki_los_f = next(i for i, k in enumerate(kins_full) if str(k.name) == "veldist")
    orblib_full.read_vel_histograms(kin_sets=[ki_los_f], skip_density=False, dtype=np.float32)
    orblib_full.vel_histograms[ki_los_f] = None
    for s in ("hst_pm", "gaia_pm"):
        ki = next(i for i, k in enumerate(kins_full) if str(k.name) == s)
        kobj = kins_full[ki]
        n_ap = int(kobj.n_spatial_bins)
        step = 64 if s == "hst_pm" else n_ap
        acc: dict[str, list[np.ndarray]] = {tag: [] for tag in hold_weights}
        with orblib_full.hold_decompressed():
            for g0 in range(0, n_ap, step):
                g1 = min(g0 + step, n_ap)
                orblib_full.read_vel_histograms(
                    kin_sets=[ki],
                    skip_density=True,
                    dtype=np.float32,
                    ap_group=(g0, g1) if s == "hst_pm" else None,
                )
                vh = orblib_full.vel_histograms[ki]
                orb_kins = np.asarray(
                    kobj.transform_orblib_to_observables(vh, c_full.settings.weight_solver_settings),
                    dtype=np.float32,
                )
                n_orb = orb_kins.shape[0]
                flat = orb_kins.reshape(n_orb, -1)
                for tag, wv in hold_weights.items():
                    m_flat = np.zeros(flat.shape[1], dtype=np.float64)
                    for o0 in range(0, n_orb, 2048):
                        m_flat += wv[o0 : o0 + 2048] @ np.asarray(flat[o0 : o0 + 2048], dtype=np.float64)
                    acc[tag].append(m_flat.reshape(g1 - g0, -1))
                orblib_full.vel_histograms[ki] = None
        for tag in hold_weights:
            save[f"{s}|model|{tag}"] = np.vstack(acc[tag])

    out_npz = OUT / "holdout_hists_p1_v2.npz"
    np.savez_compressed(out_npz, **save)
    shutil.rmtree(hold_root, ignore_errors=True)
    print(f"[holdout] Wrote {out_npz}", flush=True)


def _compute_r3_projected() -> None:
    """Verify projected R < 3\" LOS dispersion via BOTH 4-octant cylinder sum and continuous LOS ray integral."""
    summ_path = OUT / "orbit_summaries_all_v2.json"
    all_summ: dict[str, Any] = json.loads(summ_path.read_text()) if summ_path.exists() else {}

    specs = (
        ("flag_bh200_ml230", ROOT / "ref_flat_3d/NGC5139_output/models/orblib_000_000", "ml02.30"),
        ("flag_bh300_ml230", ROOT / "ref_flat_3d/NGC5139_output/models/orblib_000_001", "ml02.30"),
        ("flag_cmc0_ml230", ROOT / "ref_cmc_3d/NGC5139_output/models/orblib_000_000", "ml02.30"),
    )
    for key, mod, ml in specs:
        w = np.asarray(Table.read(mod / ml / "orbit_weights.ecsv")["weights"], dtype=np.float64)
        intmoms = next((mod / "datfil").glob("*intmom*"))
        with zipfile.ZipFile(intmoms) as zf, zf.open("intmoms.npy") as fh:
            ver = np.lib.format.read_magic(fh)
            shape, _, dtype = np.lib.format._read_array_header(fh, ver)
            per = int(np.prod(shape[1:]))
            S = np.zeros((int(np.prod(shape[1:4])), 13), dtype=np.float64)
            for i0 in range(0, shape[0], 1000):
                k = min(1000, shape[0] - i0)
                blk = np.frombuffer(fh.read(k * per * dtype.itemsize), dtype=dtype).reshape((k,) + shape[1:])
                d = blk[..., 0].reshape(k, -1)
                mm = blk[..., 1:13].reshape(k, -1, 12)
                wd = w[i0 : i0 + k, None] * d
                S[:, 0] += wd.sum(0)
                S[:, 1:] += np.einsum("kc,kcm->cm", wd, mm)
        S = S.reshape(shape[1:4] + (13,))
        d = S[..., 0]
        ok = d > 0
        m = np.zeros_like(S[..., 1:])
        m[ok] = S[ok, 1:] / d[ok, None]
        x, y, z = m[..., 0], m[..., 1], m[..., 2]
        v1 = m[..., 3:6]
        v2 = np.empty(d.shape + (3, 3))
        v2[..., 0, 0], v2[..., 1, 1], v2[..., 2, 2] = m[..., 6], m[..., 7], m[..., 8]
        v2[..., 1, 2] = v2[..., 2, 1] = m[..., 10]
        pot = (mod / "infil/parameters_pot.in").read_text().splitlines()
        inc = np.radians(float(pot[int(pot[0].split()[0]) + 2].split()[0]))
        mass = np.where(ok, d, 0.0)

        # Method 1: 4-octant symmetrized discrete cylinder
        num2, num1, den = 0.0, 0.0, 0.0
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                ys = sy * y * np.cos(inc) + sz * z * np.sin(inc)
                in3 = ok & (np.hypot(x, ys) < 3.0)
                v2_s = (
                    v2[..., 1, 1] * np.sin(inc) ** 2
                    + v2[..., 2, 2] * np.cos(inc) ** 2
                    - 2.0 * (sy * sz) * v2[..., 1, 2] * np.sin(inc) * np.cos(inc)
                )
                v1_s = -sy * v1[..., 1] * np.sin(inc) + sz * v1[..., 2] * np.cos(inc)
                num2 += float(np.sum(mass[in3] * v2_s[in3]))
                num1 += float(np.sum(mass[in3] * v1_s[in3]))
                den += float(np.sum(mass[in3]))
        sig_oct = float(np.sqrt(max(num2 / max(den, 1e-30) - (num1 / max(den, 1e-30)) ** 2, 0.0)))

        # Method 2: Continuous ray-integrated LOS dispersion over R < 3" using axisymmetric (r, |theta|) density & v2_los
        g = np.load(mod / "datfil/int_grid.npz")
        re, te = np.asarray(g["r"], float), np.asarray(g["th"], float)
        # Auto-detect whether te is latitude (z increases with index) or colatitude (z decreases with index)
        is_lat = bool(np.nanmean(z[10, -1, :]) > np.nanmean(z[10, 0, :]))
        d_r3 = (re[1:] ** 3 - re[:-1] ** 3) / 3.0
        d_ang = np.abs(np.sin(te[1:]) - np.sin(te[:-1])) if is_lat else np.abs(np.cos(te[:-1]) - np.cos(te[1:]))
        vol_rt = d_r3[:, None] * d_ang[None, :] * (0.5 * np.pi)
        m_rt = mass.sum(axis=2)
        rho_rt = m_rt / np.maximum(vol_rt, 1e-30)
        # Phi-averaged v2_los in (r, theta) using axisymmetric averaging (mean of sy*sz = +-1 cancels cross term)
        v2_yy_rt = np.sum(mass * v2[..., 1, 1], axis=2) / np.maximum(m_rt, 1e-30)
        v2_zz_rt = np.sum(mass * v2[..., 2, 2], axis=2) / np.maximum(m_rt, 1e-30)
        v2_los_rt = v2_yy_rt * np.sin(inc) ** 2 + v2_zz_rt * np.cos(inc) ** 2
        r_mid = 0.5 * (re[:-1] + re[1:])
        r_mid[0] = 0.25 * re[1]
        t_mid = 0.5 * (te[:-1] + te[1:])
        f_rho = RegularGridInterpolator((np.log(r_mid), t_mid), np.log(np.maximum(rho_rt, 1e-30)), bounds_error=False, fill_value=-70.0)
        f_v2 = RegularGridInterpolator((np.log(r_mid), t_mid), v2_los_rt, bounds_error=False, fill_value=None)
        # Integrate over sky disk R in [0.05", 3.0"] and LOS z_los in [-2500", 2500"]
        R_g = np.linspace(0.05, 3.0, 25)
        phi_g = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        z_pos = np.geomspace(0.05, 2500.0, 120)
        z_g = np.concatenate([-z_pos[::-1], z_pos])
        dz = np.gradient(z_g)
        num_ray, den_ray = 0.0, 0.0
        for Ri in R_g:
            x_sky = Ri * np.cos(phi_g)[:, None]
            y_sky = Ri * np.sin(phi_g)[:, None]
            zz = z_g[None, :]
            X = x_sky
            Y = y_sky * np.cos(inc) - zz * np.sin(inc)
            Z = y_sky * np.sin(inc) + zz * np.cos(inc)
            rr = np.sqrt(X**2 + Y**2 + Z**2)
            th = (
                np.arcsin(np.clip(np.abs(Z) / np.maximum(rr, 1e-9), 0.0, 1.0))
                if is_lat
                else np.arccos(np.clip(np.abs(Z) / np.maximum(rr, 1e-9), 0.0, 1.0))
            )
            pts = np.column_stack([np.log(np.clip(rr.ravel(), r_mid[0], r_mid[-1])), np.clip(th.ravel(), t_mid[0], t_mid[-1])])
            rho_p = np.exp(f_rho(pts)).reshape(rr.shape)
            v2_p = np.maximum(f_v2(pts), 0.0).reshape(rr.shape)
            w_ray = Ri * np.abs(dz)[None, :]
            num_ray += float(np.sum(w_ray * rho_p * v2_p))
            den_ray += float(np.sum(w_ray * rho_p))
        sig_ray = float(np.sqrt(num_ray / max(den_ray, 1e-30)))
        print(f"[r3] {key:18s}: 4-octant={sig_oct:.2f} km/s | continuous_ray={sig_ray:.2f} km/s", flush=True)
        if key in all_summ:
            all_summ[key]["sigma_los_R3"] = round(sig_ray, 2)
            all_summ[key]["sigma_los_R3_4oct"] = round(sig_oct, 2)

    summ_path.write_text(json.dumps(all_summ, indent=1) + "\n")
    print(f"[r3] Updated {summ_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=16)
    ap.add_argument("--holdout-only", action="store_true")
    ap.add_argument("--r3-only", action="store_true")
    args = ap.parse_args()
    _setup_env(args.cores)
    if not args.holdout_only:
        _compute_r3_projected()
    if not args.r3_only:
        _run_holdout(args.cores)


if __name__ == "__main__":
    main()
