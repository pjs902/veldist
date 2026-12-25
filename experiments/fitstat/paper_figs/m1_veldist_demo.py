"""Paper figure m1: veldist on one real MUSE bin (1D) and one real HST bin (2D).

usage: python m1_veldist_demo.py PACK_DIR MERGED_PARQUET [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Uses the actual production veldist posteriors stored in PACK_DIR (no separate MCMC rerun).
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

    # Pick a representative MUSE bin near median star count (~150 stars) and R ~ 80-120"
    r_m = np.hypot(np.asarray(muse_tbl["xbin"], float), np.asarray(muse_tbl["ybin"], float))
    vcent = np.asarray(muse_tbl.meta["vcent"], float)
    dv = float(muse_tbl.meta["dv"])
    edges = np.append(vcent - dv / 2.0, vcent[-1] + dv / 2.0)
    cand = np.flatnonzero((r_m > 60.0) & (r_m < 140.0))
    idx_m = int(cand[np.argmin(np.abs(r_m[cand] - 95.0))])
    losvd = np.array([float(muse_tbl[f"losvd_{j}"][idx_m]) for j in range(len(vcent))])
    dlosvd = np.array([float(muse_tbl[f"dlosvd_{j}"][idx_m]) for j in range(len(vcent))])
    s_norm = losvd.sum()
    med = losvd / s_norm / dv
    lo = np.maximum(losvd - dlosvd, 0.0) / s_norm / dv
    hi = (losvd + dlosvd) / s_norm / dv
    mu = float(np.sum((losvd / s_norm) * vcent))
    sd = float(np.sqrt(np.maximum(np.sum((losvd / s_norm) * (vcent - mu) ** 2) - dv**2 / 12.0, 1.0)))
    core = np.diff(ndtr((edges - mu) / sd)) / dv

    # Load matching raw MUSE stars near that bin for measured histogram & 4 design-matrix rows
    d = pd.read_parquet(parquet, columns=["vlos", "vlos_err", "voronoi_bin_ids_los", "selection_hq_los"])
    los = d[d.selection_hq_los == True]  # noqa: E712
    b_id = (los.groupby("voronoi_bin_ids_los").size() - 152).abs().idxmin()
    sub = los[los.voronoi_bin_ids_los == b_id]
    v_raw = sub.vlos.to_numpy(float) - np.median(sub.vlos.to_numpy(float)) + mu
    e_raw = sub.vlos_err.to_numpy(float)

    # Pick a representative HST bin from production pack_p1_final near R ~ 60-90"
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
    r2 = Ci[0, 0] * (X - m1) ** 2 + 2.0 * Ci[0, 1] * (X - m1) * (Y - m2) + Ci[1, 1] * (Y - m2) ** 2

    fig, ax = plt.subplots(1, 3, figsize=(fs.WIDE, 5.0), layout="constrained")

    ax[0].hist(v_raw, bins=edges, density=True, histtype="step", color="0.55", lw=1.6, label="Measured")
    ax[0].fill_between(vcent, lo, hi, step="mid", color=fs.PALETTE["blue"], alpha=fs.BAND, lw=0)
    ax[0].step(vcent, med, where="mid", color=fs.PALETTE["blue"], label="Deconvolved")
    ax[0].plot(vcent, core, color="k", ls="--", label="Gaussian core")
    ax[0].set_xlim(-75, 75)
    ax[0].set_xticks([-60, -30, 0, 30, 60])
    ax[0].set_ylim(0.0, 0.042)
    ax[0].set_yticks([0.0, 0.01, 0.02, 0.03, 0.04])
    ax[0].set_xlabel(r"$v_{\rm LOS} - v_{\rm sys}$ (km s$^{-1}$)")
    ax[0].set_ylabel(r"Probability density ((km s$^{-1}$)$^{-1}$)")
    ax[0].legend(frameon=False, loc="upper right", fontsize=11)

    M = _design_matrix_1d(v_raw, e_raw, edges)
    order = np.argsort(e_raw)
    pick = [order[0], order[len(e_raw) // 3], order[2 * len(e_raw) // 3], order[-1]]
    cols_m = [fs.PALETTE["blue"], fs.PALETTE["teal"], fs.PALETTE["ochre"], fs.PALETTE["rose"]]
    for col, i in zip(cols_m, pick, strict=True):
        ax[1].step(vcent, M[i], where="mid", color=col, label=rf"$\epsilon = {e_raw[i]:.1f}$ km s$^{{-1}}$")
        ax[1].axvline(v_raw[i], color=col, lw=0.9, ls=":")
    ax[1].set_xlim(-75, 75)
    ax[1].set_xticks([-60, -30, 0, 30, 60])
    ax[1].set_ylim(0.0, 1.15)
    ax[1].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax[1].set_xlabel(r"Velocity cell center (km s$^{-1}$)")
    ax[1].set_ylabel(r"Design-matrix entry $M_{ik}$")
    ax[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=11)

    im = ax[2].pcolormesh(e2d, e2d, w.T, cmap="Blues", shading="flat", rasterized=True)
    ax[2].contour(c2d, c2d, r2.T, levels=[1, 4, 9], colors="k", linewidths=1.1)
    cb = fig.colorbar(im, ax=ax[2], location="top", pad=0.03, fraction=0.055, ticks=[0.0, 0.01, 0.02])
    cb.set_label("Cell probability mass")
    ax[2].set_xlim(-60, 60)
    ax[2].set_ylim(-60, 60)
    ax[2].set_xticks([-40, -20, 0, 20, 40])
    ax[2].set_yticks([-40, -20, 0, 20, 40])
    ax[2].set_aspect("equal")
    ax[2].set_xlabel(r"$\mu_{\rm maj}$ (km s$^{-1}$)")
    ax[2].set_ylabel(r"$\mu_{\rm min}$ (km s$^{-1}$)")

    fs.letters(ax[:2])
    fs.letters([ax[2]], on_map=True, start=2)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | MUSE ap={idx_m} (R={r_m[idx_m]:.0f}\") HST ap={idx_h} (R={r_h[idx_h]:.0f}\", N={hst_z['nstarbin'][idx_h]})")


if __name__ == "__main__":
    main()
