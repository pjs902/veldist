"""Paper figure m1: veldist on one real MUSE bin (1D) and one real HST bin (2D).

usage: python m1_veldist_demo.py PACK_DIR MERGED_PARQUET [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Uses the exact same DYNAMITE MUSE Voronoi bin polygon (veldist_bins.dat) for both the raw measured
velocity histogram/design-matrix rows and the production veldist posterior in PACK_DIR.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.table import Table
from scipy.special import erfc, ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import binmap  # noqa: E402


def _design_matrix_1d(vel: np.ndarray, err: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Exact 1D error-integrated design matrix M_{ik} in float64."""
    inv = 1.0 / (np.sqrt(2.0) * err[:, None])
    hi = 0.5 * erfc(-(edges[1:][None, :] - vel[:, None]) * inv)
    lo = 0.5 * erfc(-(edges[:-1][None, :] - vel[:, None]) * inv)
    return np.maximum(hi - lo, 0.0)


def main() -> None:
    P = Path(sys.argv[1])
    parquet = Path(sys.argv[2])
    out_name = sys.argv[3] if len(sys.argv) > 3 else "m1_veldist_demo"
    fs.reset_inputs()

    muse_tbl = Table.read(fs.uses(P / "veldist_kinematics.ecsv"))
    hst_z = np.load(fs.uses(P / "hst_veldist_pm_2dhist.npz"))
    fs.uses(parquet)

    vsys = float(muse_tbl.meta.get("v_sys_kms", 232.7918))
    vcent = np.asarray(muse_tbl.meta["vcent"], float)
    dv = float(muse_tbl.meta["dv"])
    edges = np.append(vcent - dv / 2.0, vcent[-1] + dv / 2.0)

    # Map every HQ MUSE star onto the exact DYNAMITE spatial bin polygon (x_east = -x_cart)
    xe, ye, bmap = binmap(P, "veldist")
    d = pd.read_parquet(parquet, columns=["vlos", "vlos_err", "selection_hq_los", "x_cart", "y_cart"])
    los = d[d.selection_hq_los == True]  # noqa: E712
    ix = np.searchsorted(xe, -los.x_cart.to_numpy(float)) - 1
    iy = np.searchsorted(ye, los.y_cart.to_numpy(float)) - 1
    ok = (ix >= 0) & (ix < bmap.shape[0]) & (iy >= 0) & (iy < bmap.shape[1])
    star_bid = np.zeros(len(los), dtype=int)
    star_bid[ok] = bmap[ix[ok], iy[ok]]

    # Pick a well-sampled representative MUSE bin near R ~ 95" (exact same bin in both ECSV and raw catalog)
    r_m = np.hypot(np.asarray(muse_tbl["xbin"], float), np.asarray(muse_tbl["ybin"], float))
    cand = np.flatnonzero((r_m > 70.0) & (r_m < 130.0))
    idx_m = int(cand[np.argmin(np.abs(r_m[cand] - 98.0))])
    dyn_bid = int(muse_tbl["binID_dynamite"][idx_m])

    losvd = np.array([float(muse_tbl[f"losvd_{j}"][idx_m]) for j in range(len(vcent))])
    dlosvd = np.array([float(muse_tbl[f"dlosvd_{j}"][idx_m]) for j in range(len(vcent))])
    s_norm = losvd.sum()
    med = losvd / s_norm / dv
    lo = np.maximum(losvd - dlosvd, 0.0) / s_norm / dv
    hi = (losvd + dlosvd) / s_norm / dv
    mu = float(np.sum((losvd / s_norm) * vcent))
    sd = float(np.sqrt(np.maximum(np.sum((losvd / s_norm) * (vcent - mu) ** 2) - dv**2 / 12.0, 1.0)))
    core = np.diff(ndtr((edges - mu) / sd)) / dv

    in_bin = star_bid == dyn_bid
    v_raw = los.vlos.to_numpy(float)[in_bin] - vsys
    e_raw = los.vlos_err.to_numpy(float)[in_bin]

    # Pick a representative HST bin from production pack_p1_final near R ~ 75"
    r_h = np.hypot(np.asarray(hst_z["xbin"], float), np.asarray(hst_z["ybin"], float))
    idx_h = int(np.argmin(np.abs(r_h - 75.0)))
    h2 = np.asarray(hst_z["PM_2dhist"][idx_h], float)
    half = float(hst_z["vxrange"])
    K = h2.shape[0]
    e2d = np.linspace(-half, half, K + 1)
    c2d = 0.5 * (e2d[1:] + e2d[:-1])
    X, Y = np.meshgrid(c2d, c2d, indexing="ij")
    w = h2 / h2.sum()
    m1, m2 = float((w * X).sum()), float((w * Y).sum())
    C = np.array(
        [
            [(w * (X - m1) ** 2).sum(), (w * (X - m1) * (Y - m2)).sum()],
            [(w * (X - m1) * (Y - m2)).sum(), (w * (Y - m2) ** 2).sum()],
        ]
    )
    Ci = np.linalg.inv(C)

    fig, ax = plt.subplots(1, 3, figsize=(fs.WIDE, 5.0), layout="constrained")

    ax[0].hist(v_raw, bins=edges, density=True, histtype="step", color="0.55", lw=1.6, label="Raw MUSE stars")
    ax[0].fill_between(vcent, lo, hi, step="mid", color=fs.PALETTE["blue"], alpha=fs.BAND, lw=0, label=r"$68\%$ posterior")
    ax[0].step(vcent, med, where="mid", color=fs.PALETTE["blue"], label="Deconvolved LOSVD")
    ax[0].plot(vcent, core, color="k", ls="--", label="Gaussian core")
    ax[0].text(0.03, 0.84, rf"MUSE bin $R={r_m[idx_m]:.0f}''$" + "\n" + rf"($N={int(in_bin.sum())}$ stars)", transform=ax[0].transAxes, fontsize=11.0, color="0.22", va="top")
    ax[0].set_xlim(-75, 75)
    ax[0].set_xticks([-60, -30, 0, 30, 60])
    ax[0].set_ylim(0.0, 0.044)
    ax[0].set_yticks([0.0, 0.01, 0.02, 0.03, 0.04])
    ax[0].set_xlabel(r"$v_{\rm LOS} - v_{\rm sys}$ (km s$^{-1}$)")
    ax[0].set_ylabel(r"Probability density (km$^{-1}$ s)")
    ax[0].legend(frameon=False, loc="upper right", fontsize=10.5)

    M = _design_matrix_1d(v_raw, e_raw, edges)
    order = np.argsort(e_raw)
    pick = [order[0], order[len(e_raw) // 3], order[2 * len(e_raw) // 3], order[-1]]
    cols_m = [fs.PALETTE["blue"], fs.PALETTE["teal"], fs.PALETTE["ochre"], fs.PALETTE["rose"]]
    for col, i in zip(cols_m, pick, strict=True):
        ax[1].step(vcent, M[i], where="mid", color=col, label=rf"$\epsilon_i = {e_raw[i]:.1f}$ km s$^{{-1}}$")
        ax[1].plot([v_raw[i], v_raw[i]], [0.0, 0.78], color=col, lw=1.0, ls=":")
    ax[1].text(
        0.04, 0.84, "Dotted: measured $v_i$\nSteps: cell kernel",
        transform=ax[1].transAxes, fontsize=11.0, color="0.22", va="top",
        bbox={"fc": "white", "ec": "none", "alpha": 0.94, "pad": 1.4}, zorder=10,
    )
    ax[1].set_xlim(-75, 75)
    ax[1].set_xticks([-60, -30, 0, 30, 60])
    ax[1].set_ylim(0.0, 1.24)
    ax[1].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax[1].set_xlabel(r"Velocity cell center $v_k$ (km s$^{-1}$)")
    ax[1].set_ylabel(r"Error-kernel weight $M_{ik}$")
    ax[1].legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="none", loc="upper right", fontsize=10.5)

    im = ax[2].pcolormesh(e2d, e2d, w.T, cmap="Blues", shading="flat", rasterized=True)
    # Smooth high-resolution 1, 2, 3 sigma Gaussian ellipses (no coarse-grid polygon faceting)
    gf = np.linspace(-76.0, 76.0, 240)
    Xf, Yf = np.meshgrid(gf, gf, indexing="ij")
    r2_f = Ci[0, 0] * (Xf - m1) ** 2 + 2.0 * Ci[0, 1] * (Xf - m1) * (Yf - m2) + Ci[1, 1] * (Yf - m2) ** 2
    ax[2].contour(gf, gf, r2_f.T, levels=[1, 4, 9], colors="k", linewidths=1.15)
    cb = fig.colorbar(im, ax=ax[2], location="top", pad=0.04, fraction=0.06, ticks=[0.0, 0.01, 0.02])
    fs.style_colorbar(cb, "Deconvolved 2D bin prob.", labelsize=16.0, ticksize=14.0, labelpad=6.0)
    n_h_bin = int(hst_z["nstarbin"][idx_h])
    ax[2].text(
        0.50, 0.025,
        rf"\textit{{HST}} PM ($R={r_h[idx_h]:.0f}''$, $N={n_h_bin}$, $d=5.494$ kpc)" + "\n"
        + r"Contours: $1, 2, 3\sigma$ Gaussian",
        transform=ax[2].transAxes, ha="center", va="bottom", fontsize=10.2,
        bbox={"fc": "white", "ec": "none", "alpha": 0.96, "pad": 1.6}, zorder=12,
    )
    ax[2].set_xlim(-78, 78)
    ax[2].set_ylim(-86, 70)
    ax[2].set_xticks([-60, -30, 0, 30, 60])
    ax[2].set_yticks([-60, -30, 0, 30, 60])
    ax[2].set_aspect("equal")
    ax[2].set_xlabel(r"$v_{\rm maj}$ ($\mathrm{PA}=104.3^\circ$, km s$^{-1}$)")
    ax[2].set_ylabel(r"$v_{\rm min}$ ($\mathrm{PA}=14.3^\circ$, km s$^{-1}$)")

    fs.letters(ax[:2])
    fs.letters([ax[2]], on_map=True, start=2)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | MUSE binID={dyn_bid} (R={r_m[idx_m]:.0f}\", N={in_bin.sum()}, raw_mean={v_raw.mean():+.2f}, ecsv_mean={mu:+.2f}) | HST ap={idx_h} (R={r_h[idx_h]:.0f}\")")


if __name__ == "__main__":
    main()
