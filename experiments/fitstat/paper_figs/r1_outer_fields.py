"""Paper Appendix figure: Observed vs. Model SW-quadrant maps and 2D/1D fits for the 3 outer PM fields.

usage: python r1_outer_fields.py PACK_DIR MODEL_HISTS.npz TAG [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Covers Ziliotto+26 JWST (90 bins, 16.6k stars), Scalco+21 HST F2/F3 (14 bins, 4.6k stars), and
Bellini+18 HST F1 (6 bins, 3.0k stars) in two clean blocks:
  - Top 2x4 block: Observed (top row) vs. Reference Model (second row) zoomed SW-quadrant maps
    of v_T, sigma_T, sigma_R, and sigma_T/sigma_R on identical per-column colorbars.
  - Bottom 2x3 block: Representative 2D observed PM distribution + reference-model contours
    paired directly above their 1D projected v_R, v_T marginals for each of the three outer fields.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import PA_KIN, draw_power_tessellation, pm_moments  # noqa: E402

BLUES_SOFT = ListedColormap(plt.cm.Blues(np.linspace(0.0, 0.80, 256)))

OUTER_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("ziliotto_pm", "ziliotto_veldist_pm_2dhist.npz", "ziliotto_veldist", "Ziliotto+26 JWST"),
    ("scalco_pm", "scalco_f2f3_veldist_pm_2dhist.npz", "scalco_f2f3_veldist", r"Scalco+21 \textit{HST} F2/F3"),
    ("bellini_pm", "bellini_f1_veldist_pm_2dhist.npz", "bellini_f1_veldist", r"Bellini+18 \textit{HST} F1"),
)


def _dirs(mom: dict[str, np.ndarray], idx: int) -> tuple[np.ndarray, np.ndarray]:
    r_val = float(mom["R"][idx])
    rh = np.array([mom["x"][idx], mom["y"][idx]]) / r_val if r_val > 0 else np.array([1.0, 0.0])
    return rh, -np.array([-rh[1], rh[0]])


def _unit(z: np.lib.npyio.NpzFile, key: str, tag: str) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(z[f"{key}|data"], float)
    m = np.asarray(z[f"{key}|model|{tag}"], float)
    return d / np.maximum(d.sum(1, keepdims=True), 1e-300), m / np.maximum(m.sum(1, keepdims=True), 1e-300)


def main() -> None:
    pack = Path(sys.argv[1])
    hists_path = Path(sys.argv[2])
    tag = sys.argv[3]
    out_name = sys.argv[4] if len(sys.argv) > 4 else "r1_outer_fields"

    fs.reset_inputs()
    z = np.load(fs.uses(hists_path), allow_pickle=True)

    field_data: dict[str, dict[str, object]] = {}
    summary: dict[str, dict[str, tuple[float, float]]] = {}
    for key, fn, stem, title in OUTER_SPECS:
        p = fs.uses(pack / fn)
        zf = np.load(p)
        d_raw = np.asarray(z[f"{key}|data"], float)
        m_raw = np.asarray(z[f"{key}|model|{tag}"], float)
        dm = pm_moments(p, d_raw)
        mm = pm_moments(p, m_raw)
        summary[key] = {
            q: (float(np.nanmedian(dm[q] - mm[q])), float(np.sqrt(np.nanmean((dm[q] - mm[q]) ** 2))))
            for q in ("mt", "mr", "st", "sr")
        }
        d_u, m_u = _unit(z, key, tag)
        k_bin, half = zf["PM_2dhist"].shape[1], float(zf["vxrange"])
        edges = np.linspace(-half, half, k_bin + 1)
        cc = 0.5 * (edges[1:] + edges[:-1])
        med_r = float(np.median(dm["R"]))
        good_n = dm["n"] >= np.median(dm["n"])
        cand = np.flatnonzero(good_n) if np.any(good_n) else np.arange(len(dm["R"]))
        rep_idx = int(cand[np.argmin(np.abs(dm["R"][cand] - med_r))])
        field_data[key] = {
            "stem": stem,
            "title": title,
            "K": k_bin,
            "half": half,
            "edges": edges,
            "cc": cc,
            "d": d_u,
            "m": m_u,
            "dm": dm,
            "mm": mm,
            "idx": rep_idx,
        }

    fig = plt.figure(figsize=(fs.WIDE, 14.2))
    gs_top = GridSpec(2, 4, figure=fig, left=0.07, right=0.98, top=0.905, bottom=0.505, wspace=0.10, hspace=0.12)
    gs_bot = GridSpec(2, 3, figure=fig, left=0.07, right=0.98, top=0.405, bottom=0.048, hspace=0.28, wspace=0.16, height_ratios=[1.15, 0.88])

    # --- Top 2x4 block: Observed vs. Reference Model SW-quadrant kinematic maps ---
    col_specs = (
        ("mt", "coolwarm", -10.0, 10.0, [-10, -5, 0, 5, 10], r"$v_T$ (km s$^{-1}$)"),
        ("st", "viridis", 7.0, 15.0, [8, 10, 12, 14], r"$\sigma_T$ (km s$^{-1}$)"),
        ("sr", "viridis", 7.0, 15.0, [8, 10, 12, 14], r"$\sigma_R$ (km s$^{-1}$)"),
        ("aniso", "coolwarm_r", 0.75, 1.15, [0.8, 0.9, 1.0, 1.1], r"$\sigma_T / \sigma_R$"),
    )

    for c, (q, cmap, vmin, vmax, ticks, hdr) in enumerate(col_specs):
        im_top = None
        top_ax = None
        for r, (src_key, row_lbl) in enumerate((("dm", "Observed"), ("mm", "Model"))):
            ax = fig.add_subplot(gs_top[r, c])
            if r == 0:
                top_ax = ax
            # Draw Scalco first so Ziliotto's 90-bin Voronoi mosaic sits cleanly on top where F3 overlaps
            for key in ("scalco_pm", "bellini_pm", "ziliotto_pm"):
                S = field_data[key]
                mom = S[src_key]
                vals = mom["st"] / np.maximum(mom["sr"], 1e-3) if q == "aniso" else mom[q]
                im = draw_power_tessellation(
                    ax,
                    pack,
                    str(S["stem"]),
                    vals,
                    cmap,
                    vmin,
                    vmax,
                    close_mosaic_holes=True,
                    outline_color="0.15",
                    outline_lw=0.75,
                    zorder=4 if key != "ziliotto_pm" else 5,
                )
                if r == 0 and im_top is None:
                    im_top = im
            ax.plot([0.0], [0.0], marker="+", ms=8, color="k", mew=1.4, zorder=10)
            ax.add_patch(Circle((0.0, 0.0), fs.R_HL_ARCSEC, fill=False, color="0.30", ls=":", lw=1.0, zorder=8))
            ax.set_xlim(40.0, -930.0)  # East left
            ax.set_ylim(-820.0, 150.0)
            ax.set_aspect("equal")
            ax.set_xticks([0, -300, -600, -900])
            ax.set_yticks([-800, -500, -200, 100])
            ax.tick_params(labelsize=12.5)
            if r == 1:
                ax.set_xlabel(r"$x$ East (arcsec)", fontsize=14.0)
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(f"{row_lbl}\n" + r"$y$ North (arcsec)", fontsize=14.0)
            else:
                ax.set_yticklabels([])
            if r == 0 and c == 0:
                ax.text(-325.0, -255.0, "Ziliotto+26", ha="left", va="center", fontsize=13.0, color="0.12")
                ax.text(-595.0, 55.0, "Scalco+21", ha="right", va="center", fontsize=13.0, color="0.12")
                ax.text(-595.0, -700.0, "Bellini+18", ha="right", va="center", fontsize=13.0, color="0.12")
                ax.text(-165.0, -65.0, r"$r_{\rm HL}$", ha="left", va="center", fontsize=13.0, color="0.30")
            ax.text(
                0.045,
                0.925,
                f"({chr(97 + r * 4 + c)})",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=14.0,
                bbox={"boxstyle": "square,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.78},
                zorder=20,
            )

        pos = top_ax.get_position()
        cax = fig.add_axes([pos.x0, 0.928, pos.width, 0.015])
        cb = fig.colorbar(im_top, cax=cax, orientation="horizontal", ticks=ticks)
        cax.xaxis.set_ticks_position("top")
        cax.xaxis.set_label_position("top")
        fs.style_colorbar(cb, hdr, labelsize=15.0, ticksize=13.0, labelpad=5.0)

    # --- Bottom 2x3 block: 2D PM distribution + 1D v_R, v_T marginal for each outer field ---
    pa = np.radians(PA_KIN)
    maj, mnr = np.array([np.sin(pa), np.cos(pa)]), np.array([-np.cos(pa), np.sin(pa)])
    col_R, col_T = fs.PALETTE["blue"], fs.PALETTE["orange"]

    cached = []
    ymax_m = 0.0
    for key, _, _, _ in OUTER_SPECS:
        S = field_data[key]
        K, half, cc, edges = int(S["K"]), float(S["half"]), np.asarray(S["cc"]), np.asarray(S["edges"])
        idx = int(S["idx"])
        mom = S["dm"]
        d_u, m_u = np.asarray(S["d"]), np.asarray(S["m"])
        h_cell = 2.0 * half / K
        sub = (np.arange(5) + 0.5) / 5.0 - 0.5
        G1, G2 = (
            np.add.outer(g.ravel(), h_cell * o.ravel())
            for g, o in zip(np.meshgrid(cc, cc, indexing="ij"), np.meshgrid(sub, sub, indexing="ij"))
        )
        rh, th = _dirs(mom, idx)
        n_bin = max(float(mom["n"][idx]), 1.0)
        m_pair = []
        for u in (rh, th):
            pu = G1 * (u @ maj) + G2 * (u @ mnr)
            F = np.zeros((K * K, K))
            b_idx = np.clip(np.digitize(pu, edges) - 1, 0, K - 1)
            np.add.at(F, (np.repeat(np.arange(K * K), 25), b_idx.ravel()), 1.0 / 25.0)
            D_proj = d_u[idx] @ F
            M_proj = m_u[idx] @ F
            p_clip = np.clip(D_proj, 0.0, 1.0)
            E_proj = np.sqrt(p_clip * (1.0 - p_clip) / n_bin)
            m_pair.append((D_proj, M_proj, E_proj))
            ymax_m = max(ymax_m, float((D_proj + E_proj).max()), float(M_proj.max()))
        cached.append((S, idx, rh, th, m_pair))

    ytop_m = 1.22 * ymax_m
    bot_2d_axes, bot_1d_axes = [], []
    for j, (S, idx, rh, th, m_pair) in enumerate(cached):
        a2 = fig.add_subplot(gs_bot[0, j])
        am = fig.add_subplot(gs_bot[1, j])
        bot_2d_axes.append(a2)
        bot_1d_axes.append(am)

        K, half, cc = int(S["K"]), float(S["half"]), np.asarray(S["cc"])
        mom = S["dm"]
        d_u, m_u = np.asarray(S["d"]), np.asarray(S["m"])
        img_d = d_u[idx].reshape(K, K).T
        img_m = m_u[idx].reshape(K, K).T
        vmax = max(float(img_d.max()), 1e-6)
        a2.imshow(
            np.maximum(img_d, vmax * 1e-3),
            origin="lower",
            extent=[-half, half, -half, half],
            cmap=BLUES_SOFT,
            norm=LogNorm(vmax * 1e-3, vmax),
            rasterized=True,
        )
        a2.contour(cc, cc, img_m, levels=img_m.max() * np.array([1e-3, 1e-2, 0.1, 0.5]), colors="k", linewidths=1.0)
        L_vec = 0.78 * half
        for u, col, ls in ((rh, col_R, "-"), (th, col_T, "--")):
            pu = np.array([u @ maj, u @ mnr])
            a2.plot([-L_vec * pu[0], L_vec * pu[0]], [-L_vec * pu[1], L_vec * pu[1]], color="w", ls="-", lw=2.8, alpha=0.88, zorder=4)
            a2.plot([-L_vec * pu[0], L_vec * pu[0]], [-L_vec * pu[1], L_vec * pu[1]], color=col, ls=ls, lw=1.6, zorder=5)
            a2.annotate(
                "",
                xy=(L_vec * 1.04 * pu[0], L_vec * 1.04 * pu[1]),
                xytext=(L_vec * 0.72 * pu[0], L_vec * 0.72 * pu[1]),
                arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": col, "mutation_scale": 11},
                zorder=6,
            )
        a2.set_xlim(-1.02 * half, 1.02 * half)
        a2.set_ylim(-1.02 * half, 1.02 * half)
        a2.set_aspect("equal")
        a2.set_title(rf"{S['title']} ($R={mom['R'][idx]:.0f}''$)", fontsize=14.5, pad=6)
        a2.tick_params(labelsize=13.0)
        a2.set_xlabel(r"$v_{\rm maj}$ (km s$^{-1}$)", fontsize=14.5)
        if j == 0:
            a2.set_ylabel(r"$v_{\rm min}$ (km s$^{-1}$)", fontsize=14.5)

        for (D_proj, M_proj, E_proj), mk, col, ls, filled in (
            (m_pair[0], "o", col_R, "-", True),
            (m_pair[1], "s", col_T, "--", False),
        ):
            am.errorbar(cc, D_proj, E_proj, fmt=mk, color=col, mec="k", mfc=col if filled else "w", ms=5.0, capsize=0, lw=0.95, zorder=4)
            am.plot(cc, M_proj, color=col, ls=ls, lw=2.0, zorder=5)
        am.set_xlim(-0.85 * half, 0.85 * half)
        am.set_xticks([-20, 0, 20] if half <= 36.0 else [-40, -20, 0, 20, 40])
        am.set_ylim(0.0, ytop_m)
        am.set_yticks([0.0, 0.1, 0.2, 0.3])
        am.tick_params(labelsize=13.0)
        am.set_xlabel(r"$v_R, v_T$ (km s$^{-1}$)", fontsize=14.5)
        if j == 0:
            am.set_ylabel("Marginal prob.", fontsize=14.5)
        else:
            am.set_yticklabels([])

    handles = [
        plt.Line2D([], [], color=col_R, marker="o", mec="k", ls="-", label=r"PM $v_R$ ($+v_R$ arrow)"),
        plt.Line2D([], [], color=col_T, marker="s", mec="k", mfc="w", ls="--", label=r"PM $v_T$ ($+v_T$ arrow)"),
        plt.Line2D([], [], color="k", lw=2.0, label="Reference model"),
        plt.Rectangle((0, 0), 1, 1, fc=plt.cm.Blues(0.55), ec="none", label="2D PM density (log)"),
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.525, 0.443),
        ncol=4,
        frameon=False,
        fontsize=14.5,
        columnspacing=1.2,
    )

    fs.letters(bot_2d_axes, on_map=True, start=8, x=0.05, y=0.925)
    fs.letters(bot_1d_axes, start=11, x=0.05, y=0.925)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | summary={summary}")


if __name__ == "__main__":
    main()
