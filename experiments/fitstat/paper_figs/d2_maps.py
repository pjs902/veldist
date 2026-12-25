"""Paper figure d2: the binned kinematics that enter the fit, every dataset on one map per quantity.

usage: python d2_maps.py PACK_DIR [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Uses the four Paper I datasets (MUSE LOS, Gaia DR4 RVS LOS, HST F814W<18.5 PM, Gaia DR4 PM; no LVM).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402

PA_KIN = 104.3  # deg, N through E (omegaCen dynamite_frame.PA_KIN)
STRETCH = os.environ.get("D2_STRETCH", "asinh100")
EDGES = os.environ.get("D2_EDGES", "none")


def pm_moments(path: Path | str, H: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Compute Sheppard-corrected radial/tangential PM moments from a 2D histogram pack."""
    z = np.load(path)
    H = z["PM_2dhist"] if H is None else np.asarray(H).reshape(z["PM_2dhist"].shape)
    K, half = H.shape[1], float(z["vxrange"])
    h = 2.0 * half / K
    c = np.linspace(-half + h / 2.0, half - h / 2.0, K)
    w = H / np.maximum(H.sum((1, 2), keepdims=True), 1e-300)
    P1, P2 = np.meshgrid(c, c, indexing="ij")
    m1, m2 = (w * P1).sum((1, 2)), (w * P2).sum((1, 2))
    s11 = np.maximum((w * (P1 - m1[:, None, None]) ** 2).sum((1, 2)) - h**2 / 12.0, 0.0)
    s22 = np.maximum((w * (P2 - m2[:, None, None]) ** 2).sum((1, 2)) - h**2 / 12.0, 0.0)
    s12 = (w * (P1 - m1[:, None, None]) * (P2 - m2[:, None, None])).sum((1, 2))
    pa = np.radians(PA_KIN)
    maj, mnr = np.array([np.sin(pa), np.cos(pa)]), np.array([-np.cos(pa), np.sin(pa)])
    T = np.stack([maj, mnr], 1)
    x, y = np.asarray(z["xbin"], float), np.asarray(z["ybin"], float)
    R = np.hypot(x, y)
    u = np.stack([x, y], 1)
    ok = R > 0
    nr = np.where(ok, R, 1.0)[:, None]
    er, et = u / nr, np.stack([-u[:, 1], u[:, 0]], 1) / nr
    A_r, A_t = er @ T, et @ T
    mr = (A_r * np.stack([m1, m2], 1)).sum(1)
    mt = (A_t * np.stack([m1, m2], 1)).sum(1)
    S = np.stack([np.stack([s11, s12], 1), np.stack([s12, s22], 1)], 1)
    sr = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", A_r, S, A_r), 0.0))
    st = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", A_t, S, A_t), 0.0))
    return {
        "x": x,
        "y": y,
        "R": R,
        "mr": np.where(ok, mr, np.nan),
        "mt": np.where(ok, -mt, np.nan),  # mt > 0 along rotation
        "sr": np.where(ok, sr, np.nan),
        "st": np.where(ok, st, np.nan),
        "n": np.asarray(z["nstarbin"]),
    }


def los_moments(path: Path | str, H: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Compute Sheppard-corrected 1D LOS mean and dispersion from a BayesLOSVD ECSV pack."""
    tbl = Table.read(path)
    vc = np.asarray(tbl.meta["vcent"], dtype=float)
    dv = float(tbl.meta.get("dv", np.median(np.diff(vc))))
    if H is None:
        H = np.column_stack([np.asarray(tbl[f"losvd_{j}"], float) for j in range(len(vc))])
    w = H / np.maximum(H.sum(axis=1, keepdims=True), 1e-300)
    m = w @ vc
    s = np.sqrt(np.maximum((w * (vc[None] - m[:, None]) ** 2).sum(1) - dv**2 / 12.0, 0.0))
    x, y = np.asarray(tbl["xbin"], float), np.asarray(tbl["ybin"], float)
    return {"x": x, "y": y, "R": np.hypot(x, y), "v": m, "s": s}


def load(P: Path) -> tuple[dict, dict, dict, dict]:
    """Load the four Paper I kinematic datasets (HST, Gaia PM, MUSE LOS, Gaia RVS LOS)."""
    hst = pm_moments(fs.uses(P / "hst_veldist_pm_2dhist.npz"))
    gaia = pm_moments(fs.uses(P / "gaia_veldist_pm_2dhist.npz"))
    muse = los_moments(fs.uses(P / "veldist_kinematics.ecsv"))
    rvs = los_moments(fs.uses(P / "rvs_veldist_kinematics.ecsv"))
    return hst, gaia, muse, rvs


def srad(R):
    if STRETCH.startswith("pow"):
        return np.asarray(R, float) ** float(STRETCH[3:])
    r0 = float(STRETCH[5:])
    return r0 * np.arcsinh(np.asarray(R, float) / r0)


def stretch(x, y):
    R = np.hypot(x, y)
    f = srad(R) / np.where(R > 0, R, 1.0)
    return x * f, y * f


def binmap(P: Path, stem: str):
    lines = (P / f"{stem}_aperture.dat").read_text().split("\n")
    x0, y0 = map(float, lines[1].split())
    wx, wy = map(float, lines[2].split())
    nx, ny = map(int, lines[4].split())
    b = np.array((P / f"{stem}_bins.dat").read_text().split()[2:], int).reshape((nx, ny), order="F")
    return np.linspace(x0, x0 + wx, nx + 1), np.linspace(y0, y0 + wy, ny + 1), b


def fill_holes(b: np.ndarray) -> np.ndarray:
    p = np.pad(b, 1)
    nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
    hole = (b == 0) & (nb[0] > 0) & np.all(nb == nb[0], axis=0)
    return np.where(hole, nb[0], b)


def _edges(xe, ye, b):
    segs = []
    bp = np.pad(b, 1)
    for i, j in zip(*np.nonzero(bp[1:, 1:-1] != bp[:-1, 1:-1])):
        if bp[i + 1, j + 1] or bp[i, j + 1]:
            segs.append([(xe[i], ye[j]), (xe[i], ye[j + 1])])
    for i, j in zip(*np.nonzero(bp[1:-1, 1:] != bp[1:-1, :-1])):
        if bp[i + 1, j + 1] or bp[i + 1, j]:
            segs.append([(xe[i], ye[j]), (xe[i + 1], ye[j])])
    out = []
    for a, c in segs:
        t = np.linspace(0, 1, 6)[:, None]
        p = np.array(a) + t * (np.array(c) - np.array(a))
        out.append(np.stack(stretch(p[:, 0], p[:, 1]), 1))
    return out


def panel(ax, layers, cmap: str, vmin: float, vmax: float, label: str, ticks: list[float]):
    for xe, ye, b, val in layers:
        X, Y = np.meshgrid(xe, ye, indexing="ij")
        SX, SY = stretch(X, Y)
        b_fill = fill_holes(b)
        v = np.full(b_fill.shape, np.nan)
        v[b_fill > 0] = val[b_fill[b_fill > 0] - 1]
        im = ax.pcolormesh(SX, SY, np.ma.masked_invalid(v), cmap=cmap, vmin=vmin, vmax=vmax, shading="flat", rasterized=True)
        if EDGES == "bins":
            ax.add_collection(LineCollection(_edges(xe, ye, b_fill), colors="k", linewidths=0.15, alpha=0.5))
    smax = float(srad(1950))
    for r in (100, 300, 1000):
        ax.add_patch(Circle((0, 0), float(srad(r)), fill=False, color="0.35", lw=0.7, ls=":"))
        ax.text(
            float(srad(r)) * np.cos(2.35),
            float(srad(r)) * np.sin(2.35),
            rf"{r}$''$",
            color="0.15",
            fontsize=11,
            ha="center",
            va="center",
            bbox={"fc": "white", "ec": "none", "alpha": 0.72, "pad": 0.6},
        )
    ax.set_xlim(smax, -smax)
    ax.set_ylim(-smax, smax)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    cb = plt.colorbar(im, ax=ax, location="top", pad=0.03, fraction=0.055, ticks=ticks)
    cb.set_label(label)


def main() -> None:
    P = Path(sys.argv[1])
    out_name = sys.argv[2] if len(sys.argv) > 2 else "d2_maps"
    fs.reset_inputs()
    hst, gaia, muse, rvs = load(P)

    fig, ax = plt.subplots(2, 3, figsize=(fs.WIDE, 9.6), layout="constrained")
    G = {k: binmap(P, k) for k in ("hst_veldist", "gaia_veldist", "veldist", "rvs_veldist")}

    def lay(key: str, d: dict, q: str):
        return (*G[key], d[q])

    vlim, slo, shi = 10.0, 5.0, 22.0
    vticks = [-10, -5, 0, 5, 10]
    sticks = [6, 10, 14, 18, 22]

    panel(ax[0, 0], [lay("rvs_veldist", rvs, "v"), lay("veldist", muse, "v")], "PuOr_r", -vlim, vlim, r"$v_{\rm LOS}$ (km s$^{-1}$)", vticks)
    panel(ax[0, 1], [lay("gaia_veldist", gaia, "mt"), lay("hst_veldist", hst, "mt")], "PuOr_r", -vlim, vlim, r"$\mu_T$ (km s$^{-1}$)", vticks)
    panel(ax[0, 2], [lay("gaia_veldist", gaia, "mr"), lay("hst_veldist", hst, "mr")], "PuOr_r", -vlim, vlim, r"$\mu_R$ (km s$^{-1}$)", vticks)

    panel(ax[1, 0], [lay("rvs_veldist", rvs, "s"), lay("veldist", muse, "s")], "viridis", slo, shi, r"$\sigma_{\rm LOS}$ (km s$^{-1}$)", sticks)
    panel(ax[1, 1], [lay("gaia_veldist", gaia, "st"), lay("hst_veldist", hst, "st")], "viridis", slo, shi, r"$\sigma_T$ (km s$^{-1}$)", sticks)
    panel(ax[1, 2], [lay("gaia_veldist", gaia, "sr"), lay("hst_veldist", hst, "sr")], "viridis", slo, shi, r"$\sigma_R$ (km s$^{-1}$)", sticks)

    # Compass in panel (a) bottom-left (kept well inside left spine)
    ax[0, 0].annotate("", xy=(0.18, 0.22), xytext=(0.18, 0.08), xycoords="axes fraction", arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "k"})
    ax[0, 0].annotate("", xy=(0.08, 0.08), xytext=(0.18, 0.08), xycoords="axes fraction", arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "k"})
    ax[0, 0].text(0.18, 0.24, "N", transform=ax[0, 0].transAxes, ha="center", va="bottom", fontsize=12)
    ax[0, 0].text(0.065, 0.08, "E", transform=ax[0, 0].transAxes, ha="right", va="center", fontsize=12)

    fs.letters(ax.flat, on_map=True)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | HST med mu_R={np.nanmedian(hst['mr']):+.2f}, Gaia={np.nanmedian(gaia['mr']):+.2f}")


if __name__ == "__main__":
    main()
