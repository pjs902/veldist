#!/usr/bin/env python3
"""Fast HST PM diagnostic: compare 6 saved production models against PM_2dhist vs empirical h_emp.

Purpose:
  Separates (a) fixed-weight bias from raw-sigma fitting vs (b) veldist 2D-KDE/Gaussian-prior
  smoothing bias in HST PM_2dhist (which has kurtosis 1.984-1.991 vs empirical stars 1.73-1.78
  and 10x-68x excess wing mass at v>50 km/s).
  Streams ONLY hst_pm (~4-5 min/model = ~25-30 min total using contract_pm_group), saves the
  6x1406x529 predicted histograms (18 MB) to hst_6models_hmod.npz for instant future queries,
  and computes 15-pair kappa/r vs exact per-star -2lnL for:
    - PM_2dhist: raw, floor_max, pearson
    - h_emp (exact CSR empirical star histogram): floor_max(h_emp), pearson(h_emp), quad(h_emp)
    - model radial moments (sigma_1D, 2D kurtosis, P(v>50), peak) vs h_vel and h_emp.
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
from ab_score_6models import KAPPA_6, contract_pm_group, exact_star_nll  # noqa: E402
from make_mfloor_input import apply_floor  # noqa: E402


def load_hst_emp(input_dir: Path) -> dict[str, Any]:
    z = np.load(input_dir / "hst_veldist_pm_2dhist.npz")
    h3 = np.asarray(z["PM_2dhist"], dtype=np.float64)
    n_ap, nx, ny = h3.shape
    h_vel = h3.reshape(n_ap, -1)
    sig_vel = np.asarray(z["PM_2dhist_sigma"], dtype=np.float64).reshape(n_ap, -1)
    n_stars = np.asarray(z["nstarbin"], dtype=np.float64)
    rbin = np.hypot(np.asarray(z["xbin"], float), np.asarray(z["ybin"], float))
    indptr = np.asarray(z["PM_star_indptr"], dtype=np.int64)
    cell = np.asarray(z["PM_star_cell"], dtype=np.int64)
    mass = np.asarray(z["PM_star_mass"], dtype=np.float32)
    ap_id = np.asarray(z["PM_star_aperture"], dtype=np.int64)

    cnt = np.bincount(ap_id, minlength=n_ap)
    ap_ptr = np.zeros(n_ap + 1, dtype=np.int64)
    np.cumsum(cnt, out=ap_ptr[1:])

    h_emp = np.zeros_like(h_vel)
    s_idx = np.repeat(np.arange(len(ap_id)), np.diff(indptr))
    np.add.at(h_emp, (ap_id[s_idx], cell), mass.astype(np.float64))
    h_emp /= np.maximum(h_emp.sum(axis=1, keepdims=True), 1e-30)

    vxr, vyr = float(z["vxrange"]), float(z["vyrange"])
    vx = np.linspace(-vxr, vxr, nx + 1)
    vx = 0.5 * (vx[:-1] + vx[1:])
    vy = np.linspace(-vyr, vyr, ny + 1)
    vy = 0.5 * (vy[:-1] + vy[1:])
    v2 = (vx[:, None] ** 2 + vy[None, :] ** 2).ravel()

    return {
        "n_ap": n_ap,
        "n_cells": nx * ny,
        "h_vel": h_vel,
        "sig_vel": sig_vel,
        "h_emp": h_emp,
        "n_stars": n_stars,
        "rbin": rbin,
        "v2": v2,
        "indptr": indptr,
        "cell": cell,
        "mass": mass,
        "ap_ptr": ap_ptr,
    }


def ring_moments(h_norm: np.ndarray, rbin: np.ndarray, v2: np.ndarray) -> list[dict[str, Any]]:
    out = []
    for r0, r1 in [(0, 30), (30, 100), (100, 200), (200, 400)]:
        m = (rbin >= r0) & (rbin < r1)
        hm = h_norm[m]
        sig = np.sqrt((hm @ v2) / 2.0)
        kurt = (hm @ (v2**2)) / np.maximum((hm @ v2) ** 2, 1e-30)
        p50 = hm[:, v2 > 50.0**2].sum(axis=1)
        out.append(
            {
                "r": [r0, r1],
                "sig_1d_med": round(float(np.median(sig)), 3),
                "kurt_med": round(float(np.median(kurt)), 4),
                "p_v_gt_50": round(float(np.mean(p50)), 5),
                "peak_med": round(float(np.median(hm.max(axis=1))), 5),
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=W / "dr4std/grid/config_turbo_v3.yaml")
    ap.add_argument("--models-root", type=Path, default=W / "dr4std/grid/NGC5139_output/models")
    ap.add_argument("--out-json", type=Path, default=W / "dr4std/multinomial_ab/ab_hst_emp_vs_veldist.json")
    ap.add_argument("--out-npz", type=Path, default=W / "dr4std/multinomial_ab/hst_6models_hmod.npz")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg = dyn.config_reader.Configuration(str(args.config), reset_logging=False, reset_existing_output=False)
    input_dir = Path(cfg.settings.io_settings["input_directory"])
    hm = load_hst_emp(input_dir)
    n_s = np.maximum(hm["n_stars"], 1.0)[:, None]
    err_vel_raw = hm["sig_vel"]
    err_vel_fl, _ = apply_floor(hm["h_vel"], hm["sig_vel"], hm["n_stars"], mode="max")
    err_emp_fl = np.sqrt(np.maximum(hm["h_emp"], 1.0 / n_s) / n_s)
    err_emp_quad = np.sqrt(hm["h_emp"] * np.maximum(1.0 - hm["h_emp"], 0.0) / n_s + 1.0 / (n_s**2))

    stars = cfg.system.get_unique_triaxial_visible_component()
    hst_si = [i for i, k in enumerate(stars.kinematic_data) if k.name == "hst_pm"][0]
    hst_kins = stars.kinematic_data[hst_si]
    gap = int(cfg.settings.weight_solver_settings.get("gram_aperture_group", 128))
    n_ap, n_cells = hm["n_ap"], hm["n_cells"]

    per_model: dict[str, Any] = {}
    saved_hmod: dict[str, np.ndarray] = {}
    saved_mratio: dict[str, np.ndarray] = {}

    for mrel in KAPPA_6:
        mdir = (args.models_root / mrel).resolve()
        key = mdir.parent.name
        t1 = time.perf_counter()
        rel = f"{mdir.parent.name}/{mdir.name}/"
        am = cfg.all_models.table
        idx = [i for i in range(len(am)) if str(am["directory"][i]).strip().rstrip("/") == rel.rstrip("/")][0]
        model = cfg.all_models.get_model_from_row(idx)
        orblib = model.get_orblib()
        ws = dyn.weight_solvers.NNLS(config=cfg, model=model)
        w = np.asarray(Table.read(mdir / "orbit_weights.ecsv")["weights"], dtype=np.float64)

        # Find HST projected_masses slice
        ap0 = sum(stars.kinematic_data[i].n_spatial_bins for i in range(hst_si))
        prj_obs = np.asarray(ws.projected_masses[ap0 : ap0 + n_ap], dtype=np.float64)

        orblib.read_vel_histograms(kin_sets=[0], skip_density=False, dtype=np.float32)
        mod_prj = np.zeros(n_ap, dtype=np.float64)
        mod_obs = np.zeros((n_ap, n_cells), dtype=np.float64)
        with getattr(orblib, "hold_decompressed", contextlib.nullcontext)():
            for g0 in range(0, n_ap, gap):
                g1 = min(g0 + gap, n_ap)
                orblib.read_vel_histograms(kin_sets=[hst_si], skip_density=True, dtype=np.float32, ap_group=(g0, g1))
                ghist = orblib.vel_histograms[hst_si]
                mod_prj[g0:g1], mod_obs[g0:g1] = contract_pm_group(hst_kins, ghist, w)
                orblib.vel_histograms[hst_si] = None
                del ghist

        h_pos = np.maximum(mod_obs, 0.0)
        h_mod = h_pos / np.maximum(h_pos.sum(axis=1, keepdims=True), 1e-30)
        m_ratio = mod_prj / np.maximum(prj_obs, 1e-30)
        saved_hmod[key] = h_mod.astype(np.float32)
        saved_mratio[key] = m_ratio.astype(np.float64)

        nll_sh, nll_ex = exact_star_nll(hm["indptr"], hm["cell"], hm["mass"], hm["ap_ptr"], h_mod, m_ratio)
        # All metrics (shape-only, normalised h_mod vs target, plus unnormalised raw & floor)
        obs_sc = hm["h_vel"] * prj_obs[:, None]
        metrics = {
            "vel_raw_unw": float(np.divide(mod_obs - obs_sc, err_vel_raw * prj_obs[:, None], out=np.zeros_like(mod_obs), where=err_vel_raw != 0).__pow__(2).sum()),
            "vel_floor_unw": float(np.divide(mod_obs - obs_sc, err_vel_fl * prj_obs[:, None], out=np.zeros_like(mod_obs), where=err_vel_fl != 0).__pow__(2).sum()),
            "vel_floor_norm": float(((h_mod - hm["h_vel"]) / err_vel_fl).__pow__(2).sum()),
            "vel_pearson": float((n_s * ((h_mod - hm["h_vel"]) ** 2) / np.maximum(h_mod, 1.0 / n_s)).sum()),
            "emp_floor_norm": float(((h_mod - hm["h_emp"]) / err_emp_fl).__pow__(2).sum()),
            "emp_quad_norm": float(((h_mod - hm["h_emp"]) / err_emp_quad).__pow__(2).sum()),
            "emp_pearson": float((n_s * ((h_mod - hm["h_emp"]) ** 2) / np.maximum(h_mod, 1.0 / n_s)).sum()),
            "emp_kl": float((2.0 * n_s * np.where(hm["h_emp"] > 0, hm["h_emp"] * np.log(np.maximum(hm["h_emp"], 1e-30) / np.maximum(h_mod, 1e-30)), 0.0)).sum()),
            "nll_exact_shape": float(nll_sh.sum()),
            "nll_exact_ext": float(nll_ex.sum()),
        }
        # Per-ring breakdown for key metrics
        rings = []
        rbin = hm["rbin"]
        for r0, r1 in [(0, 30), (30, 100), (100, 200), (200, 400)]:
            rm = (rbin >= r0) & (rbin < r1)
            rings.append(
                {
                    "r": [r0, r1],
                    "vel_floor_norm": float(((h_mod[rm] - hm["h_vel"][rm]) / err_vel_fl[rm]).__pow__(2).sum()),
                    "emp_floor_norm": float(((h_mod[rm] - hm["h_emp"][rm]) / err_emp_fl[rm]).__pow__(2).sum()),
                    "emp_pearson": float((n_s[rm] * ((h_mod[rm] - hm["h_emp"][rm]) ** 2) / np.maximum(h_mod[rm], 1.0 / n_s[rm])).sum()),
                    "emp_kl": float((2.0 * n_s[rm] * np.where(hm["h_emp"][rm] > 0, hm["h_emp"][rm] * np.log(np.maximum(hm["h_emp"][rm], 1e-30) / np.maximum(h_mod[rm], 1e-30)), 0.0)).sum()),
                    "nll_exact_shape": float(nll_sh[rm].sum()),
                }
            )
        per_model[key] = {
            "metrics": metrics,
            "rings": rings,
            "moments": ring_moments(h_mod, hm["rbin"], hm["v2"]),
        }
        print(
            f"[{key}] {time.perf_counter()-t1:.1f}s | vel_fl={metrics['vel_floor_norm']:.1f} "
            f"emp_fl={metrics['emp_floor_norm']:.1f} emp_pear={metrics['emp_pearson']:.1f} "
            f"emp_kl={metrics['emp_kl']:.1f} nll_sh={metrics['nll_exact_shape']:.1f}",
            flush=True,
        )

    # 15-pair kappa & r vs nll_exact_shape
    models = list(per_model.keys())
    slopes = {}
    for mk in ("vel_raw_unw", "vel_floor_unw", "vel_floor_norm", "vel_pearson", "emp_floor_norm", "emp_quad_norm", "emp_pearson", "emp_kl"):
        xs, ys = [], []
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                ma, mb = models[i], models[j]
                xs.append(per_model[ma]["metrics"]["nll_exact_shape"] - per_model[mb]["metrics"]["nll_exact_shape"])
                ys.append(per_model[ma]["metrics"][mk] - per_model[mb]["metrics"][mk])
        xs_a, ys_a = np.array(xs), np.array(ys)
        slopes[mk] = {
            "kappa": round(float((xs_a @ ys_a) / max(float(xs_a @ xs_a), 1e-30)), 4),
            "r": round(float(np.corrcoef(xs_a, ys_a)[0, 1]), 4),
        }

    np.savez_compressed(
        args.out_npz,
        **{f"hmod_{k}": v for k, v in saved_hmod.items()},
        **{f"mratio_{k}": v for k, v in saved_mratio.items()},
    )
    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "data_moments": {
            "h_vel": ring_moments(hm["h_vel"], hm["rbin"], hm["v2"]),
            "h_emp": ring_moments(hm["h_emp"], hm["rbin"], hm["v2"]),
        },
        "slopes_vs_nll_exact_shape": slopes,
        "models": per_model,
    }
    args.out_json.write_text(json.dumps(payload, indent=1))
    print("\n=== HST 15-PAIR SLOPES vs nll_exact_shape ===")
    for mk, sv in slopes.items():
        print(f"  {mk:16s}: kappa={sv['kappa']:+.4f}  r={sv['r']:+.4f}")
    print(f"\nWrote {args.out_json} and {args.out_npz} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
