#!/usr/bin/env python3
"""Paper figure r11: 3-row [Data / Flagship model / Standardised residual] sky maps per dataset.

usage: python r11_dataset_maps.py PACK_DIR MODEL_HISTS.npz TAG SET [OUT_NAME]
       SET in {veldist, rvs, hst_pm, gaia_pm}
Layout matches the user-approved 3-row comparison architecture:
  - Columns = kinematic moments (v_LOS, sigma_LOS for LOS; mu_T, mu_R, sigma_T, sigma_R for PM).
  - Rows = Data, Flagship model, Residual = (Data - Model) / sigma_stat.
  - One shared top colorbar per column spans Data and Flagship model (identical physical scale).
  - One shared bottom diverging colorbar spans the entire Residual row ([-4, +4] sigma_stat),
    annotated with exact physical med & rms (km s^-1) matching r1_residuals.pdf identically.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import binmap, draw_power_tessellation, fill_holes, los_moments, pm_moments  # noqa: E402

STEM_MAP = {"veldist": "veldist", "rvs": "rvs_veldist", "hst_pm": "hst_veldist", "gaia_pm": "gaia_veldist"}
TITLE_MAP = {
    "veldist": r"MUSE LOS (166 bins)",
    "rvs": r"\textit{Gaia} DR4 RVS LOS (17 bins, $R=350''\text{--}1800''$)",
    "hst_pm": r"\textit{HST} PM ($F814W<18.5$, 1,406 bins)",
    "gaia_pm": r"\textit{Gaia} DR4 PM (69 bins, $R=300''\text{--}2100''$)",
}
# Unified matched dispersion scales within each dataset + clean 4-5 integer ticks for large colorbar fonts
FIXED_SCALE: dict[tuple[str, str], tuple[float, float, list[float]]] = {
    ("veldist", "v"): (-10.0, 10.0, [-10, -5, 0, 5, 10]),
    ("veldist", "s"): (10.0, 20.0, [10, 12, 14, 16, 18, 20]),
    ("rvs", "v"): (-10.0, 10.0, [-10, -5, 0, 5, 10]),
    ("rvs", "s"): (6.0, 14.0, [6, 8, 10, 12, 14]),
    ("hst_pm", "mt"): (-16.0, 16.0, [-16, -8, 0, 8, 16]),
    ("hst_pm", "mr"): (-6.0, 6.0, [-6, -3, 0, 3, 6]),
    ("hst_pm", "st"): (10.0, 22.0, [10, 14, 18, 22]),
    ("hst_pm", "sr"): (10.0, 22.0, [10, 14, 18, 22]),
    ("gaia_pm", "mt"): (-10.0, 10.0, [-10, -5, 0, 5, 10]),
    ("gaia_pm", "mr"): (-2.0, 2.0, [-2, -1, 0, 1, 2]),
    ("gaia_pm", "st"): (4.0, 14.0, [4, 6, 8, 10, 12, 14]),
    ("gaia_pm", "sr"): (4.0, 14.0, [4, 6, 8, 10, 12, 14]),
}
ANNULUS_MAP: dict[str, tuple[float | None, float | None]] = {
    "veldist": (None, None),
    "hst_pm": (None, None),
    "gaia_pm": (2100.0, 300.0),
    "rvs": (1800.0, 350.0),
}


def _nice_sym_ticks(lim: float) -> tuple[float, list[float]]:
    step = 0.5 if lim <= 1.2 else 1.0 if lim <= 2.5 else 2.0 if lim <= 5.5 else 5.0 if lim <= 12.0 else 10.0
    hi = float(np.ceil(lim / step) * step)
    return hi, [-hi, -0.5 * hi, 0.0, 0.5 * hi, hi]


def _nice_seq_ticks(lo: float, hi: float) -> tuple[float, float, list[float]]:
    span = max(hi - lo, 2.0)
    step = 1.0 if span <= 5.0 else 2.0 if span <= 10.0 else 4.0 if span <= 20.0 else 5.0
    blo = float(np.floor(lo / step) * step)
    bhi = float(np.ceil(hi / step) * step)
    ticks = list(np.arange(blo, bhi + 0.1 * step, step))
    if len(ticks) > 6:
        ticks = ticks[::2]
    return blo, bhi, ticks


def main() -> None:
    pack = Path(sys.argv[1])
    hists_path = Path(sys.argv[2])
    tag = sys.argv[3]
    set_name = sys.argv[4]
    out_name = sys.argv[5] if len(sys.argv) > 5 else f"r11_maps_{set_name}"

    fs.reset_inputs()
    z = np.load(fs.uses(hists_path), allow_pickle=True)
    stem = STEM_MAP[set_name]

    d_hist = np.asarray(z[f"{set_name}|data"], float)
    m_hist = np.asarray(z[f"{set_name}|model|{tag}"], float)
    if set_name in ("veldist", "rvs"):
        ecsv = fs.uses(pack / ("veldist_kinematics.ecsv" if set_name == "veldist" else "rvs_veldist_kinematics.ecsv"))
        D, M = los_moments(ecsv, d_hist), los_moments(ecsv, m_hist)
        Q = [("v", r"v_{\rm LOS}"), ("s", r"\sigma_{\rm LOS}")]
    else:
        npz = fs.uses(pack / f"{stem}_pm_2dhist.npz")
        D, M = pm_moments(npz, d_hist), pm_moments(npz, m_hist)
        Q = [("mt", r"v_T"), ("mr", r"v_R"), ("st", r"\sigma_T"), ("sr", r"\sigma_R")]

    r_out, r_in = ANNULUS_MAP[set_name]
    if r_out is not None:
        lim = r_out * 1.18
        xlo, xhi, ylo, yhi = -lim, lim, -lim * 1.10, lim
    else:
        # Generous padding below & around so compass and residual stats never intersect Voronoi bins, R_HL, or ticks
        xe, ye, b = binmap(pack, stem)
        b = fill_holes(b)
        used = np.argwhere(b > 0)
        pad = 0.08 * max(xe[-1] - xe[0], ye[-1] - ye[0])
        xlo = min(xe[used[:, 0].min()] - pad, -355.0)
        xhi = max(xe[used[:, 0].max() + 1] + pad, 355.0)
        ylo = min(ye[used[:, 1].min()] - pad, -410.0)
        yhi = max(ye[used[:, 1].max() + 1] + pad, 355.0)

    ncols = len(Q)
    fig_w = fs.WIDE * (0.72 if ncols == 2 else 1.12)
    fig_h = 11.8 if ncols == 2 else 11.8
    fig, ax = plt.subplots(3, ncols, figsize=(fig_w, fig_h), layout="constrained", squeeze=False)
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.10, wspace=0.05, hspace=0.05)

    n_bin = np.maximum(np.asarray(D["n"], float), 1.0)
    zlim = 4.0

    def draw(a, val, cmap, lo, hi):
        im = draw_power_tessellation(
            a,
            pack,
            stem,
            val,
            cmap,
            lo,
            hi,
            r_out=r_out,
            r_in=r_in,
            close_mosaic_holes=(r_out is None),
        )
        a.set_xlim(xhi, xlo)  # East left
        a.set_ylim(ylo, yhi)
        a.set_aspect("equal")
        a.add_patch(Circle((0, 0), fs.R_HL_ARCSEC, fill=False, color="0.25", ls=":", lw=0.85, zorder=8))
        return im

    stats = {}
    im_res_last = None
    for c, (q, lab) in enumerate(Q):
        d_val, m_val = D[q], M[q]
        res = d_val - m_val
        is_disp = q.startswith("s")
        if set_name in ("veldist", "rvs"):
            sig_ref = np.maximum(M["s"], 1.0)
            sig_stat = sig_ref / np.sqrt(2.0 * n_bin if is_disp else n_bin)
        else:
            sig_ref = np.maximum(M["st"] if q in ("mt", "st") else M["sr"], 1.0)
            sig_stat = sig_ref / np.sqrt(2.0 * n_bin if is_disp else n_bin)
        z_res = res / sig_stat

        if (set_name, q) in FIXED_SCALE:
            lo, hi, ticks = FIXED_SCALE[(set_name, q)]
            cm = "viridis" if is_disp else "coolwarm"
        elif is_disp:
            lo_raw, hi_raw = np.nanpercentile(d_val, [2, 98])
            lo, hi, ticks = _nice_seq_ticks(float(lo_raw), float(hi_raw))
            cm = "viridis"
        else:
            lim_raw = float(np.nanpercentile(np.abs(d_val), 98))
            hi, ticks = _nice_sym_ticks(max(lim_raw, 1.0))
            lo, cm = -hi, "coolwarm"

        im_top = draw(ax[0, c], d_val, cm, lo, hi)
        draw(ax[1, c], m_val, cm, lo, hi)
        im_res_last = draw(ax[2, c], z_res, "coolwarm", -zlim, zlim)

        cb_top = fig.colorbar(im_top, ax=ax[0, c], location="top", pad=0.05, fraction=0.072, ticks=ticks)
        fs.style_colorbar(
            cb_top,
            rf"${lab}$ (km s$^{{-1}}$)",
            labelsize=18.5 if ncols == 2 else 16.5,
            ticksize=15.5 if ncols == 2 else 13.8,
            labelpad=6.0,
        )

        med = float(np.nanmedian(res))
        rms = float(np.sqrt(np.nanmean(res**2)))
        stats[q] = (med, rms)
        ax[2, c].text(
            0.50,
            0.025,
            rf"$\Delta$: med ${med:+.2f}$, rms ${rms:.2f}$ km s$^{{-1}}$",
            transform=ax[2, c].transAxes,
            ha="center",
            va="bottom",
            fontsize=11.5 if ncols == 2 else 10.6,
            bbox={"fc": "white", "ec": "none", "alpha": 0.95, "pad": 1.6},
            zorder=20,
        )
        ax[2, c].set_xlabel(r"$x$ East (arcsec)")
        for r in range(2):
            ax[r, c].set_xticklabels([])
        if c > 0:
            for r in range(3):
                ax[r, c].set_yticklabels([])

    row_names = ("Data", "Model", "Residual")
    for r, rname in enumerate(row_names):
        ax[r, 0].set_ylabel(f"{rname}\n" + r"$y$ North (arcsec)")

    cb_bot = fig.colorbar(
        im_res_last,
        ax=ax[2, :].tolist(),
        location="bottom",
        pad=0.065,
        fraction=0.058,
        ticks=[-4, -2, 0, 2, 4],
        extend="both",
    )
    fs.style_colorbar(
        cb_bot,
        r"Standardized residual $(\mathrm{Data} - \mathrm{Model})/\sigma_{\rm stat}$ ($\Delta = \mathrm{Data}-\mathrm{Model}$)",
        labelsize=17.5,
        ticksize=16.0,
        labelpad=6.0,
    )

    # Compact N/E compass rose tucked cleanly into the expanded open lower-left margin (zero Voronoi overlap)
    ax[0, 0].annotate(
        "", xy=(0.12, 0.16), xytext=(0.12, 0.055), xycoords="axes fraction",
        arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "k"}, zorder=16,
    )
    ax[0, 0].annotate(
        "", xy=(0.045, 0.055), xytext=(0.12, 0.055), xycoords="axes fraction",
        arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "k"}, zorder=16,
    )
    ax[0, 0].text(0.12, 0.168, "N", transform=ax[0, 0].transAxes, ha="center", va="bottom", fontsize=11.5, bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 0.4}, zorder=16)
    ax[0, 0].text(0.038, 0.055, "E", transform=ax[0, 0].transAxes, ha="right", va="center", fontsize=11.5, bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 0.4}, zorder=16)

    # Put dotted R_HL, inner hole, and PM sign convention cleanly in the figure title/subtitle (zero corner clipping!)
    sub_parts = [r"dotted circle: $R_{\rm HL}=287''$"]
    if r_in is not None:
        sub_parts.append(rf"central hole: $R<{int(r_in)}''$ (\textit{{HST}}/MUSE)")
    if set_name in ("hst_pm", "gaia_pm"):
        sub_parts.append(r"$+v_T$: CCW, $+v_R$: out ($d=5.494$ kpc)")
    subtitle = r" $\cdot$ ".join(sub_parts)

    fs.letters(ax.flat, on_map=True)
    fig.suptitle(TITLE_MAP[set_name] + "\n" + subtitle, fontsize=15.0 if ncols == 2 else 16.0, y=1.045, linespacing=1.25)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | {stats}")


if __name__ == "__main__":
    main()
