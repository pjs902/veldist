"""Paper figure d2: the binned kinematics that enter the fit, strictly linear wide + inner zoom maps.

usage: python d2_maps.py PACK_DIR [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Uses the seven fitted Paper I datasets:
  - LOS: MUSE (inner) + Gaia DR4 RVS (wide)
  - PM:  HST F814W<18.5 (inner) + Gaia DR4 PM (wide) + Ziliotto+26, Scalco+21, Bellini+18 outer fields
Every panel uses strictly linear sky coordinates (x East, y North in arcsec) with zero radial warping:
each of the six kinematic moments is shown as a paired [Wide | Inner (+-355")] card with zoom connectors.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.collections import PolyCollection
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Circle, ConnectionPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from scipy.ndimage import binary_closing, binary_fill_holes

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from veldist.binning import (  # noqa: E402
    extract_footprint_path_arrays,
    load_bin_geometry,
    recover_power_diagram,
    save_bin_geometry,
)

PA_KIN = 104.3  # deg, N through E (omegaCen dynamite_frame.PA_KIN)
OUTER_PM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ziliotto_pm", "ziliotto_veldist_pm_2dhist.npz", "ziliotto_veldist"),
    ("scalco_pm", "scalco_f2f3_veldist_pm_2dhist.npz", "scalco_f2f3_veldist"),
    ("bellini_pm", "bellini_f1_veldist_pm_2dhist.npz", "bellini_f1_veldist"),
)
_GEOM_CACHE: dict[tuple[str, str], dict[str, object]] = {}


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
    """Compute Sheppard-corrected 1D LOS mean, dispersion, real per-bin N, and median star error."""
    p = Path(path)
    tbl = Table.read(p)
    vc = np.asarray(tbl.meta["vcent"], dtype=float)
    dv = float(tbl.meta.get("dv", np.median(np.diff(vc))))
    if H is None:
        H = np.column_stack([np.asarray(tbl[f"losvd_{j}"], float) for j in range(len(vc))])
    w = H / np.maximum(H.sum(axis=1, keepdims=True), 1e-300)
    m = w @ vc
    s = np.sqrt(np.maximum((w * (vc[None] - m[:, None]) ** 2).sum(1) - dv**2 / 12.0, 0.0))
    x, y = np.asarray(tbl["xbin"], float), np.asarray(tbl["ybin"], float)
    sp = p.with_name(p.stem + "_stars.npz")
    err_med = np.zeros(len(x), dtype=float)
    if "nstarbin" in tbl.colnames:
        n = np.asarray(tbl["nstarbin"], float)
    elif sp.exists():
        with np.load(sp) as sz:
            ap = np.asarray(sz["LOS_star_aperture"], int)
            er = np.asarray(sz["LOS_star_err"], float)
        n = np.array([max(int(np.sum(ap == i)), 1) for i in range(len(x))], dtype=float)
        err_med = np.array([float(np.median(er[ap == i])) if np.any(ap == i) else 0.0 for i in range(len(x))], dtype=float)
    else:
        n = np.full(len(x), 140.0)
    return {"x": x, "y": y, "R": np.hypot(x, y), "v": m, "s": s, "n": n, "err_med": err_med}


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


def _annulus_path(r_out: float, r_in: float | None = None, n_pts: int = 180) -> MplPath:
    """Build a smooth circular disk or annular clipping Path (CCW outer, CW inner)."""
    th = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    v_out = np.column_stack([r_out * np.cos(th), r_out * np.sin(th)])
    v_out = np.vstack([v_out, v_out[0]])
    c_out = np.full(len(v_out), MplPath.LINETO, dtype=np.uint8)
    c_out[0] = MplPath.MOVETO
    c_out[-1] = MplPath.CLOSEPOLY
    if r_in is None or r_in <= 0.0:
        return MplPath(v_out, c_out)
    v_in = np.column_stack([r_in * np.cos(th[::-1]), r_in * np.sin(th[::-1])])
    v_in = np.vstack([v_in, v_in[0]])
    c_in = np.full(len(v_in), MplPath.LINETO, dtype=np.uint8)
    c_in[0] = MplPath.MOVETO
    c_in[-1] = MplPath.CLOSEPOLY
    return MplPath(np.vstack([v_out, v_in]), np.concatenate([c_out, c_in]))


def load_or_build_geometry(
    pack: Path,
    stem: str,
    *,
    close_mosaic_holes: bool = True,
    r_max: float | None = None,
) -> dict[str, object]:
    """Load saved Power-Diagram polygon geometry, or recover and persist it cleanly."""
    key = (str(pack), stem)
    if key in _GEOM_CACHE:
        return _GEOM_CACHE[key]

    geom_path = pack / f"{stem}_geometry.npz"
    pm_npz = pack / f"{stem}_pm_2dhist.npz"
    geom: dict[str, object] | None = None
    if geom_path.exists():
        geom = load_bin_geometry(geom_path)
    elif pm_npz.exists():
        with np.load(pm_npz, allow_pickle=True) as z:
            if "poly_indptr" in z.files and "poly_xy" in z.files:
                geom = load_bin_geometry(pm_npz)

    if geom is None:
        xe, ye, b = binmap(pack, stem)
        b_fill = fill_holes(b)
        rec = recover_power_diagram(xe, ye, b_fill, r_max=r_max, maxiter=100)
        fp_v, fp_c = rec["footprint_verts"], rec["footprint_codes"]
        if close_mosaic_holes:
            mask = binary_fill_holes(binary_closing(b_fill > 0, iterations=1))
            fp_v, fp_c = extract_footprint_path_arrays(xe, ye, mask)
        save_bin_geometry(
            geom_path,
            rec["polygons"],
            bin_ids=np.arange(1, int(b_fill.max()) + 1),
            gen_xy=rec["gen_xy"],
            rbin=rec["rbin"],
            footprint_verts=fp_v,
            footprint_codes=fp_c,
        )
        geom = load_bin_geometry(geom_path)
    elif close_mosaic_holes and (pack / f"{stem}_aperture.dat").exists():
        # Ensure clean closed outer footprint for mosaic datasets (no sparse internal pixel specks)
        xe, ye, b = binmap(pack, stem)
        mask = binary_fill_holes(binary_closing(fill_holes(b) > 0, iterations=1))
        geom["footprint_verts"], geom["footprint_codes"] = extract_footprint_path_arrays(xe, ye, mask)

    _GEOM_CACHE[key] = geom
    return geom


def draw_power_tessellation(
    ax,
    pack: Path,
    stem: str,
    vals: np.ndarray,
    cmap: str,
    vmin: float,
    vmax: float,
    *,
    r_out: float | None = None,
    r_in: float | None = None,
    close_mosaic_holes: bool = True,
    outline_color: str | None = None,
    outline_lw: float = 0.75,
    zorder: int = 3,
):
    """Draw exact vector Power-Diagram polygons clipped cleanly to the survey footprint."""
    geom = load_or_build_geometry(pack, stem, close_mosaic_holes=close_mosaic_holes, r_max=r_out)
    raw_polys: list[np.ndarray] = geom["polygons"]  # type: ignore[assignment]
    polys, cv = [], []
    for p, v in zip(raw_polys, vals, strict=True):
        if len(p) >= 3 and np.isfinite(v):
            polys.append(p)
            cv.append(float(v))

    pc = PolyCollection(
        polys,
        array=np.asarray(cv, dtype=float),
        cmap=cmap,
        edgecolor="face",
        linewidths=0.22,
        zorder=zorder,
    )
    pc.set_clim(vmin, vmax)
    ax.add_collection(pc)

    clip_path: MplPath | None = None
    if r_out is not None:
        clip_path = _annulus_path(r_out, r_in=r_in)
    elif "footprint_verts" in geom and "footprint_codes" in geom:
        fv = np.asarray(geom["footprint_verts"], dtype=float)
        fc = np.asarray(geom["footprint_codes"], dtype=np.uint8)
        if len(fv) > 0:
            clip_path = MplPath(fv, fc)

    if clip_path is not None:
        clip_patch = PathPatch(clip_path, transform=ax.transData, facecolor="none", edgecolor="none")
        ax.add_patch(clip_patch)
        pc.set_clip_path(clip_patch)
        if outline_color is not None:
            ax.add_patch(
                PathPatch(
                    clip_path,
                    transform=ax.transData,
                    facecolor="none",
                    edgecolor=outline_color,
                    lw=outline_lw,
                    zorder=zorder + 1,
                )
            )
    return pc


def add_outer_fields(
    ax,
    pack: Path,
    S: dict[str, dict[str, np.ndarray]],
    q: str,
    cmap: str,
    vmin: float,
    vmax: float,
) -> None:
    """Overlay the 3 fitted outer JWST/HST fields using exact Power-Diagram polygons & footprint outlines."""
    for key, _, stem in OUTER_PM_SPECS:
        if key not in S or q not in S[key]:
            continue
        draw_power_tessellation(
            ax,
            pack,
            stem,
            S[key][q],
            cmap,
            vmin,
            vmax,
            close_mosaic_holes=True,
            outline_color="k",
            outline_lw=0.75,
            zorder=5,
        )


def render_twin_linear_figure(
    pack: Path,
    S: dict[str, dict[str, np.ndarray]],
    quantities: list[tuple[str, str, str, float, float, list[float], str]],
    out_name: str,
    *,
    notes: dict[str, str] | None = None,
    notes_out: dict[str, str] | None = None,
    shared_cbar_label: str | None = None,
    col_cbar_labels: tuple[str, str] | None = None,
) -> Path:
    """Render 3x2 paired linear [Wide | Inner (+-355")] cards with shared top colorbars."""
    fig = plt.figure(figsize=(fs.WIDE, 11.6))
    outer_gs = GridSpec(3, 2, figure=fig, hspace=0.28, wspace=0.14, left=0.06, right=0.97, top=0.875, bottom=0.055)

    # Left col: means (v_LOS, v_T, v_R); Right col: dispersions (sig_LOS, sig_T, sig_R)
    order = [0, 3, 1, 4, 2, 5]
    col_im: dict[int, object] = {}
    col_ticks: dict[int, list[float]] = {}
    for idx_card, qi in enumerate(order):
        r, c = divmod(idx_card, 2)
        kind, q, cmap, vmin, vmax, ticks, lab = quantities[qi]
        sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer_gs[r, c], wspace=0.09)
        ax_out = fig.add_subplot(sub[0, 0])
        ax_in = fig.add_subplot(sub[0, 1])

        ilim = 355.0
        if kind == "los":
            olim = 1660.0
            wide_lbl = r"\textit{Gaia} RVS"
            inner_lbl = r"MUSE ($\pm 355''$)"
            im = draw_power_tessellation(
                ax_out, pack, "rvs_veldist", S["rvs"][q], cmap, vmin, vmax, r_out=1400.0, r_in=340.0, zorder=2
            )
            draw_power_tessellation(ax_out, pack, "veldist", S["veldist"][q], cmap, vmin, vmax, zorder=4)
            draw_power_tessellation(ax_in, pack, "veldist", S["veldist"][q], cmap, vmin, vmax, zorder=4)
        else:
            olim = 2360.0
            wide_lbl = r"\textit{Gaia} PM"
            inner_lbl = r"\textit{HST} PM ($\pm 355''$)"
            im = draw_power_tessellation(
                ax_out, pack, "gaia_veldist", S["gaia_pm"][q], cmap, vmin, vmax, r_out=2000.0, r_in=300.0, zorder=2
            )
            draw_power_tessellation(ax_out, pack, "hst_veldist", S["hst_pm"][q], cmap, vmin, vmax, zorder=4)
            draw_power_tessellation(ax_in, pack, "hst_veldist", S["hst_pm"][q], cmap, vmin, vmax, zorder=4)
        if c not in col_im:
            col_im[c] = im
            col_ticks[c] = ticks

        for a, lim in ((ax_out, olim), (ax_in, ilim)):
            a.set_xlim(lim, -lim)  # East left
            a.set_ylim(-lim, lim)
            a.set_aspect("equal")
            a.add_patch(Circle((0, 0), 287.0, fill=False, color="0.25", ls=":", lw=0.9, zorder=8))

        ax_out.add_patch(
            Rectangle((-ilim, -ilim), 2 * ilim, 2 * ilim, fill=False, edgecolor="k", lw=1.0, ls="--", zorder=9)
        )
        for sy in (-1, 1):
            fig.add_artist(
                ConnectionPatch(
                    xyA=(-ilim, sy * ilim),
                    coordsA=ax_out.transData,
                    xyB=(ilim, sy * ilim),
                    coordsB=ax_in.transData,
                    color="0.50",
                    lw=0.65,
                    ls="--",
                    alpha=0.60,
                    zorder=1,
                )
            )

        otk = [-1500, 0, 1500] if olim > 1800 else [-1000, 0, 1000]
        ax_out.set_xticks(otk)
        ax_out.set_yticks(otk)
        ax_in.set_xticks([-300, 0, 300])
        ax_in.set_yticks([-300, 0, 300])
        ax_in.yaxis.tick_right()
        ax_out.tick_params(labelsize=13.5)
        ax_in.tick_params(labelsize=13.5)
        if r == 2:
            ax_out.set_xlabel(r"$x$ East (arcsec)", fontsize=15.5)
            ax_in.set_xlabel(r"$x$ East (arcsec)", fontsize=15.5)
        if c == 0:
            ax_out.set_ylabel(r"$y$ North (arcsec)", fontsize=15.5)

        # Clean card header centered above the [Wide | Inner] pair (zero redundant colorbars!)
        pos_l = ax_out.get_position()
        pos_r = ax_in.get_position()
        fig.text(
            0.5 * (pos_l.x0 + pos_r.x1),
            pos_l.y1 + 0.008,
            f"({chr(97 + idx_card)}) {lab}",
            ha="center",
            va="bottom",
            fontsize=15.5,
        )
        ax_out.text(
            0.03,
            0.97,
            wide_lbl,
            transform=ax_out.transAxes,
            ha="left",
            va="top",
            fontsize=14.0,
            bbox={"fc": "white", "ec": "none", "alpha": 0.90, "pad": 1.5},
            zorder=20,
        )
        ax_in.text(
            0.03,
            0.97,
            inner_lbl,
            transform=ax_in.transAxes,
            ha="left",
            va="top",
            fontsize=14.0,
            bbox={"fc": "white", "ec": "none", "alpha": 0.90, "pad": 1.5},
            zorder=20,
        )
        if notes_out and q in notes_out:
            ax_out.text(
                0.50,
                0.025,
                notes_out[q],
                transform=ax_out.transAxes,
                ha="center",
                va="bottom",
                fontsize=11.5,
                bbox={"fc": "white", "ec": "none", "alpha": 0.92, "pad": 1.5},
                zorder=20,
            )
        if notes and q in notes:
            ax_in.text(
                0.50,
                0.025,
                notes[q],
                transform=ax_in.transAxes,
                ha="center",
                va="bottom",
                fontsize=11.5,
                bbox={"fc": "white", "ec": "none", "alpha": 0.92, "pad": 1.5},
                zorder=20,
            )

        if idx_card == 0:
            cy0 = 0.21 if (notes_out and q in notes_out) else 0.09
            cy1 = cy0 + 0.14
            cx0 = 0.19 if (notes_out and q in notes_out) else 0.22
            cx1 = cx0 - 0.10
            ax_out.annotate(
                "", xy=(cx0, cy1), xytext=(cx0, cy0), xycoords="axes fraction",
                arrowprops={"arrowstyle": "->", "lw": 1.3, "color": "k"}, zorder=15,
            )
            ax_out.annotate(
                "", xy=(cx1, cy0), xytext=(cx0, cy0), xycoords="axes fraction",
                arrowprops={"arrowstyle": "->", "lw": 1.3, "color": "k"}, zorder=15,
            )
            ax_out.text(cx0, cy1 + 0.015, "N", transform=ax_out.transAxes, ha="center", va="bottom", fontsize=14.0, zorder=15)
            ax_out.text(cx1 - 0.015, cy0, "E", transform=ax_out.transAxes, ha="right", va="center", fontsize=14.0, zorder=15)

    ext = "both" if notes is not None else "neither"
    if shared_cbar_label is not None:
        cax = fig.add_axes([0.24, 0.925, 0.52, 0.018])
        cb = fig.colorbar(col_im[0], cax=cax, orientation="horizontal", ticks=col_ticks[0], extend=ext)
        cax.xaxis.set_ticks_position("top")
        cax.xaxis.set_label_position("top")
        fs.style_colorbar(cb, shared_cbar_label, labelsize=17.5, ticksize=15.0, labelpad=6.0)
    elif col_cbar_labels is not None:
        for c, (x0, w) in enumerate(((0.08, 0.39), (0.55, 0.39))):
            cax = fig.add_axes([x0, 0.925, w, 0.018])
            cb = fig.colorbar(col_im[c], cax=cax, orientation="horizontal", ticks=col_ticks[c], extend=ext)
            cax.xaxis.set_ticks_position("top")
            cax.xaxis.set_label_position("top")
            fs.style_colorbar(cb, col_cbar_labels[c], labelsize=17.5, ticksize=15.0, labelpad=6.0)

    pdf = fs.save(fig, out_name)
    plt.close(fig)
    return pdf


def load(pack: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load (hst_pm, gaia_pm, muse, rvs) kinematic moment dicts from a datapack directory."""
    return (
        pm_moments(fs.uses(pack / "hst_veldist_pm_2dhist.npz")),
        pm_moments(fs.uses(pack / "gaia_veldist_pm_2dhist.npz")),
        los_moments(fs.uses(pack / "veldist_kinematics.ecsv")),
        los_moments(fs.uses(pack / "rvs_veldist_kinematics.ecsv")),
    )


def main() -> None:
    P = Path(sys.argv[1])
    out_name = sys.argv[2] if len(sys.argv) > 2 else "d2_maps"
    fs.reset_inputs()
    S: dict[str, dict[str, np.ndarray]] = {
        "hst_pm": pm_moments(fs.uses(P / "hst_veldist_pm_2dhist.npz")),
        "gaia_pm": pm_moments(fs.uses(P / "gaia_veldist_pm_2dhist.npz")),
        "veldist": los_moments(fs.uses(P / "veldist_kinematics.ecsv")),
        "rvs": los_moments(fs.uses(P / "rvs_veldist_kinematics.ecsv")),
    }
    for key, fn, _ in OUTER_PM_SPECS:
        pf = P / fn
        if pf.exists():
            S[key] = pm_moments(fs.uses(pf))

    vlim, slo, shi = 10.0, 5.0, 22.0
    vticks = [-10, -5, 0, 5, 10]
    sticks = [6, 10, 14, 18, 22]
    quantities = [
        ("los", "v", "coolwarm", -vlim, vlim, vticks, r"Line-of-sight velocity $v_{\rm LOS}$"),
        ("pm", "mt", "coolwarm", -vlim, vlim, vticks, r"Tangential velocity $v_T$"),
        ("pm", "mr", "coolwarm", -vlim, vlim, vticks, r"Radial velocity $v_R$"),
        ("los", "s", "viridis", slo, shi, sticks, r"Line-of-sight dispersion $\sigma_{\rm LOS}$"),
        ("pm", "st", "viridis", slo, shi, sticks, r"Tangential dispersion $\sigma_T$"),
        ("pm", "sr", "viridis", slo, shi, sticks, r"Radial dispersion $\sigma_R$"),
    ]
    pdf = render_twin_linear_figure(
        P,
        S,
        quantities,
        out_name,
        col_cbar_labels=(r"Mean velocity (km s$^{-1}$)", r"Velocity dispersion (km s$^{-1}$)"),
    )
    print(f"saved {pdf} | HST med mu_R={np.nanmedian(S['hst_pm']['mr']):+.2f}, Gaia={np.nanmedian(S['gaia_pm']['mr']):+.2f}")


if __name__ == "__main__":
    main()
