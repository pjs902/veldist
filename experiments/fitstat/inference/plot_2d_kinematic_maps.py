#!/usr/bin/env python3
"""Generate 2D kinematic maps (Data, Turbo#1 Model, Residual = Model - Data)
across all 5 omega Cen Gaia DR4 DYNAMITE datasets:
  1. kin_maps_2d_los.png : MUSE LOSVD (v, sigma), LVM (v, sigma), Gaia RVS (v, sigma)
  2. kin_maps_2d_pm.png  : HST PM (sigma_2D full, sigma_2D R<50" core zoom, sigma_x/sigma_y),
                           Gaia DR4 PM (sigma_2D, sigma_x/sigma_y)
"""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.usetex"] = False
matplotlib.rcParams["font.size"] = 9.5
matplotlib.rcParams["axes.titlesize"] = 10.5
matplotlib.rcParams["axes.labelsize"] = 9.0
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

AUDIT_DIR = "/Users/pesmith/research/veldist/experiments/fitstat/inference/audit_iter6"


def _scatter_map(ax, x, y, val, cmap, vmin, vmax, s, title, cbar_label, symmetric=False, lim=None):
    if symmetric:
        vabs = max(abs(vmin), abs(vmax), 1e-3)
        norm = TwoSlopeNorm(vmin=-vabs, vcenter=0.0, vmax=vabs)
        sc = ax.scatter(x, y, c=val, cmap=cmap, norm=norm, s=s, edgecolors="none", rasterized=True)
    else:
        sc = ax.scatter(x, y, c=val, cmap=cmap, vmin=vmin, vmax=vmax, s=s, edgecolors="none", rasterized=True)
    ax.set_aspect("equal", "box")
    if lim is not None:
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
    ax.set_title(title, pad=4)
    ax.grid(alpha=0.2, lw=0.5)
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, fontsize=8.0)
    cb.ax.tick_params(labelsize=7.5)
    return sc


def make_2d_maps() -> list[str]:
    audit = json.load(open(os.path.join(AUDIT_DIR, "part2_deep_audit.json")))
    coords = json.load(open(os.path.join(AUDIT_DIR, "dataset_coords_diag.json")))
    pm_t1 = audit["profiles_mod"]["Turbo#1 006_007"]
    pm_l1 = audit["profiles_mod"]["Legacy#1 005_004"]

    # ------------------------------------------------------------------
    # Figure 1: LOS 2D Maps (MUSE v, MUSE sigma, LVM v, LVM sigma, RVS v, RVS sigma)
    # ------------------------------------------------------------------
    rows_los = [
        ("MUSE LOSVD $v$", "veldist", "v", 38, 320, True, "RdBu_r"),
        ("MUSE LOSVD $\\sigma$", "veldist", "sig", 38, 320, False, "inferno"),
        ("LVM $v$ (med $dv=0.63$)", "lvm", "v", 55, 800, True, "RdBu_r"),
        ("LVM $\\sigma$ (unweighted: $d\\sigma=100$)", "lvm", "sig", 55, 800, False, "inferno"),
        ("Gaia DR4 RVS $v$", "rvs", "v", 130, 2500, True, "RdBu_r"),
        ("Gaia DR4 RVS $\\sigma$", "rvs", "sig", 130, 2500, False, "inferno"),
    ]

    fig, axes = plt.subplots(len(rows_los), 4, figsize=(16.8, 22.0), dpi=150)
    for r_idx, (rlabel, dname, kind, ptsz, lim, is_vel, cmap) in enumerate(rows_los):
        cd = coords[dname]
        x = np.asarray(cd["x"], float)
        y = np.asarray(cd["y"], float)
        if kind == "v":
            v_d = np.asarray(cd["v_d"], float)
            v_m = np.asarray(pm_t1[dname]["mu_m"], float)
            v_l = np.asarray(pm_l1[dname]["mu_m"], float)
            # Note: check sign alignment between data v and model mu_m
            corr_dm = np.corrcoef(v_d[np.isfinite(v_d)], v_m[np.isfinite(v_m)])[0, 1]
            vabs = float(np.nanpercentile(np.abs(np.concatenate([v_d, v_m])), 97))
            vmin, vmax = -vabs, vabs
            res_lim = float(np.nanpercentile(np.abs(v_m - v_d), 95))
            diff_lim = max(0.5, float(np.nanpercentile(np.abs(v_m - v_l), 97)))
            unit = r"[km s$^{-1}$]"
            extra = f" (r={corr_dm:+.2f})"
        else:
            v_d = np.asarray(cd["sig_d"], float)
            v_m = np.asarray(pm_t1[dname]["sig_m"], float)
            v_l = np.asarray(pm_l1[dname]["sig_m"], float)
            vmin = float(np.nanpercentile(np.concatenate([v_d, v_m]), 3))
            vmax = float(np.nanpercentile(np.concatenate([v_d, v_m]), 97))
            res_lim = max(1.5, float(np.nanpercentile(np.abs(v_m - v_d), 95)))
            diff_lim = max(0.3, float(np.nanpercentile(np.abs(v_m - v_l), 97)))
            unit = r"[km s$^{-1}$]"
            extra = ""

        res = v_m - v_d
        diff_tl = v_m - v_l
        med_res = float(np.nanmedian(res))
        rms_res = float(np.sqrt(np.nanmean(res ** 2)))

        _scatter_map(axes[r_idx, 0], x, y, v_d, cmap, vmin, vmax, ptsz, f"{rlabel}: Data", unit, symmetric=is_vel, lim=lim)
        _scatter_map(axes[r_idx, 1], x, y, v_m, cmap, vmin, vmax, ptsz, f"Turbo#1 (006_007){extra}", unit, symmetric=is_vel, lim=lim)
        _scatter_map(axes[r_idx, 2], x, y, res, "RdBu_r", -res_lim, res_lim, ptsz, f"Model − Data (med={med_res:+.2f}, rms={rms_res:.2f})", r"$\Delta$ [km s$^{-1}$]", symmetric=True, lim=lim)
        _scatter_map(axes[r_idx, 3], x, y, diff_tl, "PuOr_r", -diff_lim, diff_lim, ptsz, f"Turbo#1 − Legacy#1 (med={np.nanmedian(diff_tl):+.2f})", r"$\Delta$ [km s$^{-1}$]", symmetric=True, lim=lim)

        axes[r_idx, 0].set_ylabel("y [arcsec]")
        if r_idx == len(rows_los) - 1:
            for c_i in range(4):
                axes[r_idx, c_i].set_xlabel("x [arcsec]")

    fig.suptitle("2D Line-of-Sight Kinematic Maps: Data vs Turbo#1 (006_007) vs Legacy#1 (005_004)", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    p_los = os.path.join(AUDIT_DIR, "kin_maps_2d_los.png")
    fig.savefig(p_los, dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Proper Motion 2D Maps (HST full, HST R<50" core zoom, HST anisotropy sx/sy, Gaia PM full, Gaia sx/sy)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(5, 4, figsize=(16.8, 18.5), dpi=150)
    pm_rows = [
        ("HST PM $\\sigma_{2D}$ (full)", "hst_pm", "s2d", 8, 320, None),
        ("HST PM $\\sigma_{2D}$ (IMBH core $R<50''$)", "hst_pm", "s2d", 65, 52, 52.0),
        ("HST PM $\\sigma_x / \\sigma_y$ (anisotropy)", "hst_pm", "ratio", 8, 320, None),
        ("Gaia DR4 PM $\\sigma_{2D}$ (full)", "gaia_pm", "s2d", 95, 2050, None),
        ("Gaia DR4 PM $\\sigma_x / \\sigma_y$", "gaia_pm", "ratio", 95, 2050, None),
    ]
    for r_idx, (rlabel, dname, mode, ptsz, lim, rcut) in enumerate(pm_rows):
        cd = coords[dname]
        x = np.asarray(cd["x"], float)
        y = np.asarray(cd["y"], float)
        rad = np.hypot(x, y)
        mk = (rad <= rcut) if rcut is not None else np.ones_like(rad, dtype=bool)
        x, y = x[mk], y[mk]

        sx_d, sy_d = np.asarray(cd["sx_d"], float)[mk], np.asarray(cd["sy_d"], float)[mk]
        sx_t1, sy_t1 = np.asarray(pm_t1[dname]["sx_m"], float)[mk], np.asarray(pm_t1[dname]["sy_m"], float)[mk]
        sx_l1, sy_l1 = np.asarray(pm_l1[dname]["sx_m"], float)[mk], np.asarray(pm_l1[dname]["sy_m"], float)[mk]

        if mode == "s2d":
            v_d = np.sqrt(0.5 * (sx_d ** 2 + sy_d ** 2))
            v_m = np.sqrt(0.5 * (sx_t1 ** 2 + sy_t1 ** 2))
            v_l = np.sqrt(0.5 * (sx_l1 ** 2 + sy_l1 ** 2))
            cmap = "inferno"
            vmin = float(np.nanpercentile(np.concatenate([v_d, v_m]), 2))
            vmax = float(np.nanpercentile(np.concatenate([v_d, v_m]), 98))
            res_lim = max(0.8, float(np.nanpercentile(np.abs(v_m - v_d), 95)))
            diff_lim = max(0.3, float(np.nanpercentile(np.abs(v_m - v_l), 97)))
            unit = r"[km s$^{-1}$]"
            sym = False
        else:
            v_d = sx_d / np.maximum(sy_d, 1e-6) - 1.0
            v_m = sx_t1 / np.maximum(sy_t1, 1e-6) - 1.0
            v_l = sx_l1 / np.maximum(sy_l1, 1e-6) - 1.0
            cmap = "RdBu_r"
            vabs = max(0.10, float(np.nanpercentile(np.abs(np.concatenate([v_d, v_m])), 95)))
            vmin, vmax = -vabs, vabs
            res_lim = max(0.08, float(np.nanpercentile(np.abs(v_m - v_d), 95)))
            diff_lim = max(0.03, float(np.nanpercentile(np.abs(v_m - v_l), 97)))
            unit = r"$\sigma_x/\sigma_y - 1$"
            sym = True

        res = v_m - v_d
        diff_tl = v_m - v_l
        med_res = float(np.nanmedian(res))
        rms_res = float(np.sqrt(np.nanmean(res ** 2)))

        _scatter_map(axes[r_idx, 0], x, y, v_d, cmap, vmin, vmax, ptsz, f"{rlabel}: Data", unit, symmetric=sym, lim=lim)
        _scatter_map(axes[r_idx, 1], x, y, v_m, cmap, vmin, vmax, ptsz, "Turbo#1 (006_007)", unit, symmetric=sym, lim=lim)
        _scatter_map(axes[r_idx, 2], x, y, res, "RdBu_r", -res_lim, res_lim, ptsz, f"Model − Data (med={med_res:+.2f}, rms={rms_res:.2f})", r"$\Delta$", symmetric=True, lim=lim)
        _scatter_map(axes[r_idx, 3], x, y, diff_tl, "PuOr_r", -diff_lim, diff_lim, ptsz, f"Turbo#1 − Legacy#1 (med={np.nanmedian(diff_tl):+.2f})", r"$\Delta$", symmetric=True, lim=lim)

        axes[r_idx, 0].set_ylabel("y [arcsec]")
        if r_idx == len(pm_rows) - 1:
            for c_i in range(4):
                axes[r_idx, c_i].set_xlabel("x [arcsec]")

    fig.suptitle("2D Proper-Motion Maps (incl. R < 50\" IMBH Core Zoom): Data vs Turbo#1 vs Legacy#1", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    p_pm = os.path.join(AUDIT_DIR, "kin_maps_2d_pm.png")
    fig.savefig(p_pm, dpi=150)
    plt.close(fig)

    print("Saved 2D maps:", p_los, p_pm)
    return [p_los, p_pm]


if __name__ == "__main__":
    make_2d_maps()
