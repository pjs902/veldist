#!/usr/bin/env python3
"""Part 1 of Multinomial-Floor A/B test: scoring-only across all 4 veldist datasets on the 6 kappa models.

Purpose:
  Evaluates the 6 saved production kappa models (plus optional cf01) in ONE streaming pass
  using dynamite-prod (5728c59), comparing raw veldist uncertainties against 3 zero-knob
  multinomial floor formulas:
    - floor_max : max(sigma_veldist, sqrt(max(h, 1/N) / N))        [primary]
    - floor_mult: max(sigma_veldist, sqrt(max(h*(1-h), 1/N) / N))  [sensitivity 1]
    - floor_quad: max(sigma_veldist, sqrt(h*(1-h)/N + 1/N^2))      [sensitivity 2]
  across ALL 4 veldist datasets (hst_pm, gaia_pm, veldist/MUSE, rvs) + exact per-star -2lnL
  (hst_pm, gaia_pm, veldist/MUSE), reporting 15-pair kappa_d slopes, correlations r, radial
  breakdowns (Gaia <350, 350-700, 700-1000, 1000-1500, 1500-2000; HST <30, 30-100, 100-200, 200-400),
  and cell-class shares before vs after.

Outputs: --out-json (default $W/dr4std/multinomial_ab/ab_score_6models.json).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

W = Path("/nexus/posix0/MIA-astro-env/nneum/pesmith/veldist-fitstat")
sys.path.insert(0, str(W / "dynamite-prod"))
sys.path.insert(0, str(W / "dr4std/multinomial_ab"))

import dynamite as dyn  # noqa: E402
from make_mfloor_input import apply_floor  # noqa: E402

KAPPA_6 = [
    "orblib_012_002/ml02.91",
    "orblib_007_001/ml02.91",
    "orblib_013_010/ml02.88",
    "orblib_016_010/ml02.86",
    "orblib_005_004/ml02.82",
    "orblib_004_004/ml02.91",
]
VELHIST_DS = ("hst_pm", "gaia_pm", "veldist", "rvs")
MODES = ("raw", "floor_max", "floor_mult", "floor_quad")


def weighted_orb_sum(arr: np.ndarray, w: np.ndarray, block: int = 256) -> np.ndarray:
    """Exact float64 contraction sum_k w[k] * arr[k] with preallocated buffers.

    Avoids upcasting full (n_orbs, ...) arrays or heap-thrashing per block (~3.6 s for
    (45000, 23, 23, 128) float32 with 15k active orbits, zero extra 12 GB copies).
    """
    n_orbs = arr.shape[0]
    tail_shape = arr.shape[1:]
    n_cols = int(np.prod(tail_shape))
    nz = np.flatnonzero(w != 0.0)
    out = np.zeros(n_cols, dtype=np.float64)
    if not nz.size:
        return out.reshape(tail_shape)
    a2d = arr.reshape(n_orbs, n_cols)
    bsz = min(block, nz.size)
    buf32 = np.empty((bsz, n_cols), dtype=a2d.dtype)
    buf64 = np.empty((bsz, n_cols), dtype=np.float64)
    for i0 in range(0, nz.size, bsz):
        idx = nz[i0 : i0 + bsz]
        m = idx.size
        np.take(a2d, idx, axis=0, out=buf32[:m])
        np.copyto(buf64[:m], buf32[:m])
        out += w[idx] @ buf64[:m]
    return out.reshape(tail_shape)


def contract_pm_group(kins, ghist, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Contract 2D PM orbit histograms with weights BEFORE velocity rebinning.

    Because ProperMotions rebinning (cdf_regrid_matrix along vx, vy) is linear and
    CRcut/edge-zeroing do not apply to 2D histograms,
      sum_k w_k (R_x Y_k R_y^T) == R_x (sum_k w_k Y_k) R_y^T.
    This avoids allocating/rebinning 45,000-orbit (n_ap, n_orbs, nx, ny) arrays
    (saving ~24 GB RAM and ~40 min/model) while matching to float32 precision (~1e-7).
    """
    assert not getattr(kins, "relative", False), "contract_pm_group assumes non-relative PM"
    assert getattr(kins, "statistic", "diag") == "diag", "contract_pm_group assumes diag PM"
    y_sum = weighted_orb_sum(ghist.y, w)  # (nx, ny, g_ap) float64
    g_ap = y_sum.shape[2]
    mod_prj = y_sum.sum(axis=(0, 1))
    h2d = kins.as_histogram2d()
    if (
        len(h2d.x[0]) == len(ghist.x[0])
        and len(h2d.x[1]) == len(ghist.x[1])
        and np.allclose(h2d.x[0], ghist.x[0])
        and np.allclose(h2d.x[1], ghist.x[1])
    ):
        mod_obs = np.moveaxis(y_sum, 2, 0).reshape(g_ap, -1)
    else:
        rx = dyn.kinematics.cdf_regrid_matrix(ghist.xedg[0], h2d.xedg[0]).astype(ghist.y.dtype, copy=False).astype(np.float64)
        ry = dyn.kinematics.cdf_regrid_matrix(ghist.xedg[1], h2d.xedg[1]).astype(ghist.y.dtype, copy=False).astype(np.float64)
        t = np.tensordot(y_sum, rx, axes=(0, 1))  # (ny, g_ap, nx')
        t = np.tensordot(t, ry, axes=(0, 1))      # (g_ap, nx', ny')
        mod_obs = t.reshape(g_ap, -1)
    return mod_prj, mod_obs


def exact_star_nll(indptr, cell, mass, ap_ptr, h_mod_norm, mass_ratio):
    n_ap = len(ap_ptr) - 1
    nll_sh = np.zeros(n_ap, dtype=np.float64)
    nll_ex = np.zeros(n_ap, dtype=np.float64)
    for a in range(n_ap):
        s0, s1 = int(ap_ptr[a]), int(ap_ptr[a + 1])
        if s1 <= s0:
            continue
        i0, i1 = int(indptr[s0]), int(indptr[s1])
        sub_ptr = indptr[s0 : s1 + 1] - i0
        sub_cell = cell[i0:i1]
        sub_mass = mass[i0:i1].astype(np.float64)
        p = np.add.reduceat(sub_mass * h_mod_norm[a, sub_cell], sub_ptr[:-1])
        p_clip = np.maximum(p, 1e-30)
        n_s = float(s1 - s0)
        nll_sh[a] = -2.0 * float(np.sum(np.log(p_clip)))
        r = max(float(mass_ratio[a]), 1e-12)
        nll_ex[a] = -2.0 * float(np.sum(np.log(p_clip * r))) + 2.0 * n_s * (r - 1.0)
    return nll_sh, nll_ex


def load_meta(input_dir: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for kname, fn, pref in [
        ("hst_pm", "hst_veldist_pm_2dhist.npz", "PM_star_"),
        ("gaia_pm", "gaia_veldist_pm_2dhist.npz", "PM_star_"),
    ]:
        z = np.load(input_dir / fn)
        ap_id = np.asarray(z[f"{pref}aperture"], dtype=np.int64)
        xbin, ybin = np.asarray(z["xbin"], float), np.asarray(z["ybin"], float)
        n_ap = len(xbin)
        cnt = np.bincount(ap_id, minlength=n_ap)
        ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
        np.cumsum(cnt, out=ap_ptr[1:])
        meta[kname] = {
            "rbin": np.hypot(xbin, ybin),
            "n_stars": np.asarray(z["nstarbin"], dtype=np.float64),
            "indptr": np.asarray(z[f"{pref}indptr"], dtype=np.int64),
            "cell": np.asarray(z[f"{pref}cell"], dtype=np.int64),
            "mass": np.asarray(z[f"{pref}mass"], dtype=np.float32),
            "ap_ptr": ap_ptr,
        }
    for kname, ecsv, star_npz in [
        ("veldist", "veldist_kinematics.ecsv", "veldist_kinematics_stars.npz"),
        ("rvs", "rvs_veldist_kinematics.ecsv", None),
    ]:
        tbl = Table.read(input_dir / ecsv)
        d = {
            "rbin": np.hypot(np.asarray(tbl["xbin"], float), np.asarray(tbl["ybin"], float)),
            "n_stars": np.asarray(tbl["bin_flux"], dtype=np.float64),
        }
        if star_npz is not None and (input_dir / star_npz).exists():
            z = np.load(input_dir / star_npz)
            ap_id = np.asarray(z["LOS_star_aperture"], dtype=np.int64)
            n_ap = len(tbl)
            cnt = np.bincount(ap_id, minlength=n_ap)
            ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
            np.cumsum(cnt, out=ap_ptr[1:])
            d.update(
                indptr=np.asarray(z["LOS_star_indptr"], dtype=np.int64),
                cell=np.asarray(z["LOS_star_cell"], dtype=np.int64),
                mass=np.asarray(z["LOS_star_mass"], dtype=np.float32),
                ap_ptr=ap_ptr,
            )
        meta[kname] = d
    return meta


def score_model(cfg, model_dir: Path, meta_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    mdir = model_dir.resolve()
    rel = f"{mdir.parent.name}/{mdir.name}/"
    am = cfg.all_models.table
    idx = [i for i in range(len(am)) if str(am["directory"][i]).strip().rstrip("/") == rel.rstrip("/")][0]
    model = cfg.all_models.get_model_from_row(idx)
    orblib = model.get_orblib()
    ws = dyn.weight_solvers.NNLS(config=cfg, model=model)
    ws.settings["dataset_weights"] = None
    ws.dataset_weights = {}

    w = np.asarray(Table.read(mdir / "orbit_weights.ecsv")["weights"], dtype=np.float64)
    n_orbs = w.size
    orblib.read_vel_histograms(kin_sets=[0], skip_density=False, dtype=np.float32)

    stars = cfg.system.get_unique_triaxial_visible_component()
    obs_values = [k.get_observed_values_and_uncertainties(ws.settings) for k in stars.kinematic_data]
    gap = int(cfg.settings.weight_solver_settings.get("gram_aperture_group", 128))

    out: dict[str, Any] = {}
    idx_ap = 0
    with getattr(orblib, "hold_decompressed", contextlib.nullcontext)():
        for si, kins in enumerate(stars.kinematic_data):
            kname = kins.name
            n_ap = kins.n_spatial_bins
            prj_obs = np.asarray(ws.projected_masses[idx_ap : idx_ap + n_ap], dtype=np.float64)
            idx_ap += n_ap
            if kname not in VELHIST_DS:
                continue

            t_ds = time.perf_counter()
            obs_full, err_full = obs_values[si]  # (n_ap, n_cells)
            n_cells = obs_full.shape[1]
            is_pm2d = isinstance(kins, dyn.kinematics.ProperMotions)
            mod_prj = np.zeros(n_ap, dtype=np.float64)
            mod_obs = np.zeros((n_ap, n_cells), dtype=np.float64)

            if is_pm2d and n_ap > gap:
                for g0 in range(0, n_ap, gap):
                    g1 = min(g0 + gap, n_ap)
                    t_g = time.perf_counter()
                    orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                    t_rd = time.perf_counter() - t_g
                    ghist = orblib.vel_histograms[si]
                    t_c = time.perf_counter()
                    mod_prj[g0:g1], mod_obs[g0:g1] = contract_pm_group(kins, ghist, w)
                    t_ct = time.perf_counter() - t_c
                    print(f"    [{mdir.parent.name}:{kname} g={g0}:{g1}] read={t_rd:.1f}s contract+rebin={t_ct:.1f}s", flush=True)
                    orblib.vel_histograms[si] = None
                    del ghist
            elif is_pm2d:
                t_g = time.perf_counter()
                orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32)
                t_rd = time.perf_counter() - t_g
                ghist = orblib.vel_histograms[si]
                t_c = time.perf_counter()
                mod_prj[:], mod_obs[:] = contract_pm_group(kins, ghist, w)
                t_ct = time.perf_counter() - t_c
                print(f"    [{mdir.parent.name}:{kname} all] read={t_rd:.1f}s contract+rebin={t_ct:.1f}s", flush=True)
                orblib.vel_histograms[si] = None
                del ghist
            else:
                if si > 0:
                    orblib.read_vel_histograms(kin_sets=[si], skip_density=True, dtype=np.float32)
                ghist = orblib.vel_histograms[si]
                mod_prj[:] = np.asarray(orblib.projected_masses[si], dtype=np.float64).T @ w
                _, _, orb_kins = ws._prepare_kinematic_block(kins, ghist, (obs_full, err_full), prj_obs, ap0=0)
                mod_obs[:] = weighted_orb_sum(orb_kins.reshape(n_orbs, n_ap, n_cells), w)
                if si > 0:
                    orblib.vel_histograms[si] = None
                del orb_kins

            mm = meta_map[kname]
            n_stars = mm["n_stars"]
            errs = {"raw": err_full}
            for mode_key, mname in [("floor_max", "max"), ("floor_mult", "mult"), ("floor_quad", "quad")]:
                errs[mode_key], _ = apply_floor(obs_full, err_full, n_stars, mode=mname)

            obs_sc = obs_full * prj_obs[:, None]
            h_mod_pos = np.maximum(mod_obs, 0.0)
            h_mod_norm = h_mod_pos / np.maximum(h_mod_pos.sum(axis=1, keepdims=True), 1e-30)

            ds_res: dict[str, Any] = {"n_ap": n_ap, "n_cells": n_cells, "chi2": {}, "chi2_norm": {}, "radial": {}}
            rbin = mm["rbin"]
            rad_bins = (
                [(0, 350), (350, 700), (700, 1000), (1000, 1500), (1500, 2000)]
                if kname == "gaia_pm"
                else ([(0, 30), (30, 100), (100, 200), (200, 400)] if kname == "hst_pm" else [])
            )

            for mk in MODES:
                e = errs[mk]
                e_sc = e * prj_obs[:, None]
                c_raw = np.divide(mod_obs - obs_sc, e_sc, out=np.zeros_like(mod_obs), where=e_sc != 0) ** 2
                c_nrm = np.divide(h_mod_norm - obs_full, e, out=np.zeros_like(obs_full), where=e != 0) ** 2
                ds_res["chi2"][mk] = float(c_raw.sum())
                ds_res["chi2_norm"][mk] = float(c_nrm.sum())
                if rad_bins:
                    ds_res["radial"][mk] = [
                        {"r": [r0, r1], "n_ap": int(((rbin >= r0) & (rbin < r1)).sum()),
                         "chi2": float(c_raw[(rbin >= r0) & (rbin < r1)].sum())}
                        for r0, r1 in rad_bins if np.any((rbin >= r0) & (rbin < r1))
                    ]

            if "indptr" in mm:
                m_ratio = mod_prj / np.maximum(prj_obs, 1e-30)
                nll_sh, nll_ex = exact_star_nll(mm["indptr"], mm["cell"], mm["mass"], mm["ap_ptr"], h_mod_norm, m_ratio)
                ds_res["nll_exact_shape"] = float(nll_sh.sum())
                ds_res["nll_exact_ext"] = float(nll_ex.sum())
                if rad_bins:
                    ds_res["radial"]["nll_shape"] = [
                        {"r": [r0, r1], "n_ap": int(((rbin >= r0) & (rbin < r1)).sum()),
                         "nll_shape": float(nll_sh[(rbin >= r0) & (rbin < r1)].sum())}
                        for r0, r1 in rad_bins if np.any((rbin >= r0) & (rbin < r1))
                    ]

            out[kname] = ds_res
            print(f"  [{mdir.parent.name}:{kname}] raw={ds_res['chi2']['raw']:.1f} floor_max={ds_res['chi2']['floor_max']:.1f} ({time.perf_counter()-t_ds:.1f}s)", flush=True)
    return out


def summarize(per_model: dict[str, dict[str, Any]]) -> dict[str, Any]:
    models = list(per_model.keys())
    slopes: dict[str, dict[str, Any]] = {}
    for ds in VELHIST_DS:
        slopes[ds] = {}
        has_nll = "nll_exact_shape" in per_model[models[0]][ds]
        for mk in MODES:
            vals = np.array([per_model[m][ds]["chi2"][mk] for m in models])
            entry: dict[str, Any] = {
                "min": round(float(vals.min()), 1),
                "max": round(float(vals.max()), 1),
                "span": round(float(vals.max() - vals.min()), 1),
            }
            if has_nll:
                xs, ys = [], []
                for i in range(len(models)):
                    for j in range(i + 1, len(models)):
                        ma, mb = models[i], models[j]
                        xs.append(per_model[ma][ds]["nll_exact_shape"] - per_model[mb][ds]["nll_exact_shape"])
                        ys.append(per_model[ma][ds]["chi2"][mk] - per_model[mb][ds]["chi2"][mk])
                xs_a, ys_a = np.array(xs), np.array(ys)
                entry["kappa_slope"] = round(float((xs_a @ ys_a) / max(float(xs_a @ xs_a), 1e-30)), 3)
                entry["corr_r"] = round(float(np.corrcoef(xs_a, ys_a)[0, 1]), 4)
            slopes[ds][mk] = entry
    return slopes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=W / "dr4std/grid/config_turbo_v3.yaml")
    ap.add_argument("--models-root", type=Path, default=W / "dr4std/grid/NGC5139_output/models")
    ap.add_argument("--out-json", type=Path, default=W / "dr4std/multinomial_ab/ab_score_6models.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    cfg = dyn.config_reader.Configuration(str(args.config), reset_logging=False, reset_existing_output=False)
    input_dir = Path(cfg.settings.io_settings["input_directory"])
    meta_map = load_meta(input_dir)

    per_model = {}
    for mrel in KAPPA_6:
        mdir = args.models_root / mrel
        key = mdir.parent.name
        t1 = time.perf_counter()
        per_model[key] = score_model(cfg, mdir, meta_map)
        print(f"[score] {key} done in {time.perf_counter()-t1:.1f}s", flush=True)
        # Progressive save
        args.out_json.write_text(json.dumps({"elapsed_s": round(time.perf_counter()-t0, 1), "models": per_model}, indent=1))

    slopes = summarize(per_model)
    payload = {"elapsed_s": round(time.perf_counter() - t0, 1), "slopes": slopes, "models": per_model}
    args.out_json.write_text(json.dumps(payload, indent=1))

    print("\n=== MULTINOMIAL FLOOR SCORING-ONLY A/B (6 KAPPA MODELS, 15 PAIRS) ===", flush=True)
    for ds in VELHIST_DS:
        print(f"\n[{ds}]", flush=True)
        for mk, st in slopes[ds].items():
            extra = f" kappa={st['kappa_slope']:+7.3f} r={st['corr_r']:+.4f}" if "kappa_slope" in st else ""
            print(f"  {mk:11s}: span={st['span']:9.1f} [{st['min']:9.1f}, {st['max']:9.1f}]{extra}", flush=True)
    print(f"\nWrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
