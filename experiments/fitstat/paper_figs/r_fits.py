"""Paper figure r_fits: direct comparison of deconvolved data and model velocity distributions.

usage: python r_fits.py PACK_DIR MODEL_HISTS.npz TAG [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Shows 4 representative bins ordered by radius across MUSE LOS, Gaia DR4 RVS LOS, HST PM (2D + R/T marginals),
and Gaia DR4 PM (2D + R/T marginals), with shared row-wise y-limits and finite-sample 1D marginal uncertainties.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.colors import ListedColormap, LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import PA_KIN, pm_moments  # noqa: E402

BLUES_SOFT = ListedColormap(plt.cm.Blues(np.linspace(0.0, 0.80, 256)))


def _choose(score: np.ndarray, mask: np.ndarray) -> int:
    sc = np.where(mask, score, -np.inf)
    return int(np.argmax(sc))


def _demo_los(R: np.ndarray, v: np.ndarray) -> list[tuple[int, str]]:
    al = np.ones(len(R), bool)
    picks = {
        _choose(-R, al): "inner",
        _choose(v, al): "receding",
        _choose(-v, al): "approaching",
        _choose(R, al): "outer",
    }
    order = np.argsort(R)
    for frac in (0.25, 0.5, 0.75, 0.1, 0.9):
        if len(picks) >= 4:
            break
        idx = int(order[int(frac * (len(order) - 1))])
        picks.setdefault(idx, "mid")
    return sorted(picks.items(), key=lambda t: R[t[0]])[:4]


def _demo_pm(m: dict[str, np.ndarray]) -> list[tuple[int, str]]:
    big = m["n"] >= np.median(m["n"])
    ratio = m["st"] / m["sr"]
    al = (m["R"] > 0) & (m["n"] >= max(50, int(0.75 * np.median(m["n"]))))
    rot = _choose(m["mt"] * np.sqrt(m["n"]) / np.maximum(m["st"], 1e-3), big)
    ani = _choose(-ratio, big)
    cen = _choose(-m["R"], m["R"] > 0)
    if m["R"][cen] >= 0.8 * m["R"][rot]:
        cen = int(np.argsort(m["R"])[len(m["R"]) // 2])
    out = _choose(m["R"], al)
    seen: list[tuple[int, str]] = []
    for idx, role in ((cen, "inner"), (rot, "rot"), (ani, "aniso"), (out, "outer")):
        if idx not in {i for i, _ in seen}:
            seen.append((idx, role))
    order = np.argsort(m["R"])
    for frac in (0.3, 0.6, 0.8):
        if len(seen) >= 4:
            break
        idx = int(order[int(frac * (len(order) - 1))])
        if idx not in {i for i, _ in seen}:
            seen.append((idx, "mid"))
    return sorted(seen[:4], key=lambda t: m["R"][t[0]])


def _dirs(S: dict, i: int) -> tuple[np.ndarray, np.ndarray]:
    R = S["R"][i]
    rh = np.array([S["x"][i], S["y"][i]]) / R if R > 0 else np.array([1.0, 0.0])
    return rh, -np.array([-rh[1], rh[0]])


def _unit(z: np.lib.npyio.NpzFile, s: str, tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.asarray(z[f"{s}|data"], float)
    e = np.asarray(z[f"{s}|err"], float)
    m = np.asarray(z[f"{s}|model|{tag}"], float)
    nd = np.maximum(d.sum(1, keepdims=True), 1e-300)
    nm = np.maximum(m.sum(1, keepdims=True), 1e-300)
    return d / nd, e / nd, m / nm


def main() -> None:
    pack = Path(sys.argv[1])
    hists_path = Path(sys.argv[2])
    tag = sys.argv[3]
    out_name = sys.argv[4] if len(sys.argv) > 4 else "r_fits"

    fs.reset_inputs()
    z = np.load(fs.uses(hists_path), allow_pickle=True)

    los_data = {}
    for s, fname, col in (
        ("veldist", "veldist_kinematics.ecsv", fs.DATASET_COLOR["muse"]),
        ("rvs", "rvs_veldist_kinematics.ecsv", fs.DATASET_COLOR["rvs"]),
    ):
        tbl = Table.read(fs.uses(pack / fname))
        vc = np.asarray(tbl.meta["vcent"], float)
        d, e, m = _unit(z, s, tag)
        R = np.hypot(np.asarray(tbl["xbin"], float), np.asarray(tbl["ybin"], float))
        vmean = d @ vc
        los_data[s] = {"vc": vc, "d": d, "e": e, "m": m, "R": R, "col": col, "cols": _demo_los(R, vmean)}

    pa = np.radians(PA_KIN)
    maj, mnr = np.array([np.sin(pa), np.cos(pa)]), np.array([-np.cos(pa), np.sin(pa)])
    pm_data = {}
    for s, fname in (("hst_pm", "hst_veldist_pm_2dhist.npz"), ("gaia_pm", "gaia_veldist_pm_2dhist.npz")):
        p = fs.uses(pack / fname)
        zf = np.load(p)
        K, half = zf["PM_2dhist"].shape[1], float(zf["vxrange"])
        d, e, m = _unit(z, s, tag)
        edges = np.linspace(-half, half, K + 1)
        cc = 0.5 * (edges[1:] + edges[:-1])
        mom = pm_moments(p, d)
        pm_data[s] = {
            "K": K,
            "half": half,
            "edges": edges,
            "cc": cc,
            "d": d,
            "e": e,
            "m": m,
            "n": np.asarray(zf["nstarbin"], float),
            "R": mom["R"],
            "x": mom["x"],
            "y": mom["y"],
            "cols": _demo_pm(mom),
        }

    fig, ax = plt.subplots(6, 4, figsize=(fs.WIDE, 20.0), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.07, hspace=0.05)
    col_R, col_T = fs.PALETTE["blue"], fs.PALETTE["orange"]

    # Rows 0, 1: MUSE & RVS 1D LOSVDs (shared y-limit across each row; suppress zero-bin error bars)
    for r, (s, ytag, mk_los) in enumerate(
        (("veldist", "MUSE\nBin prob.", "o"), ("rvs", r"\textit{Gaia} DR4 RVS" + "\nBin prob.", "D"))
    ):
        S = los_data[s]
        ymax_row = max(
            max(float((S["d"][idx] + S["e"][idx]).max()), float(S["m"][idx].max())) for idx, _ in S["cols"]
        )
        ytop = 1.18 * ymax_row
        for j, (idx, _) in enumerate(S["cols"]):
            a = ax[r, j]
            nz = S["d"][idx] > 1e-4
            a.errorbar(S["vc"][nz], S["d"][idx][nz], S["e"][idx][nz], fmt=mk_los, color=S["col"], mec="k", mfc=S["col"], ms=4.5, capsize=0, lw=0.9, zorder=4)
            a.plot(S["vc"], S["m"][idx], color="k", lw=1.8, zorder=5)
            a.set_xlim(-65.0, 65.0)
            a.set_xticks([-50, 0, 50])
            a.set_ylim(0.0, ytop)
            a.text(0.96, 0.94, rf"$R={S['R'][idx]:.0f}''$", transform=a.transAxes, ha="right", va="top", fontsize=13.0)
            if j == 0:
                a.set_ylabel(ytag)
            else:
                a.set_yticklabels([])
            if r == 1:
                a.set_xlabel(r"$v_{\rm LOS}$ (km s$^{-1}$)")
            else:
                a.set_xticklabels([])

    # Rows 2-3 (HST) and 4-5 (Gaia DR4)
    for base_r, (s, ytag) in ((2, ("hst_pm", r"\textit{HST}")), (4, ("gaia_pm", r"\textit{Gaia} DR4"))):
        S = pm_data[s]
        K, half, cc, edges = S["K"], S["half"], S["cc"], S["edges"]
        h_cell = 2.0 * half / K
        sub = (np.arange(5) + 0.5) / 5.0 - 0.5
        G1, G2 = (np.add.outer(g.ravel(), h_cell * o.ravel()) for g, o in zip(np.meshgrid(cc, cc, indexing="ij"), np.meshgrid(sub, sub, indexing="ij")))

        # Precompute projected marginals so all 4 columns share one clean row-wide y-limit
        row_marg_max = 0.0
        cached_margs = []
        for idx, _ in S["cols"]:
            rh, th = _dirs(S, idx)
            n_bin = max(float(S["n"][idx]), 1.0)
            m_pair = []
            for u in (rh, th):
                pu = G1 * (u @ maj) + G2 * (u @ mnr)
                F = np.zeros((K * K, K))
                b_idx = np.clip(np.digitize(pu, edges) - 1, 0, K - 1)
                np.add.at(F, (np.repeat(np.arange(K * K), 25), b_idx.ravel()), 1.0 / 25.0)
                D_proj = S["d"][idx] @ F
                M_proj = S["m"][idx] @ F
                # Finite-sample multinomial 1D marginal uncertainty sqrt(p(1-p)/N) avoids empty-cell quadrature floor explosion
                p_clip = np.clip(D_proj, 0.0, 1.0)
                E_proj = np.sqrt(p_clip * (1.0 - p_clip) / n_bin)
                m_pair.append((D_proj, M_proj, E_proj))
                row_marg_max = max(row_marg_max, float((D_proj + E_proj).max()), float(M_proj.max()))
            cached_margs.append((idx, rh, th, m_pair))

        ytop_m = 1.18 * row_marg_max
        for j, (idx, rh, th, m_pair) in enumerate(cached_margs):
            a2 = ax[base_r, j]
            img_d = S["d"][idx].reshape(K, K).T
            img_m = S["m"][idx].reshape(K, K).T
            vmax = max(float(img_d.max()), 1e-6)
            a2.imshow(np.maximum(img_d, vmax * 1e-3), origin="lower", extent=[-half, half, -half, half], cmap=BLUES_SOFT, norm=LogNorm(vmax * 1e-3, vmax), rasterized=True)
            a2.contour(cc, cc, img_m, levels=img_m.max() * np.array([1e-3, 1e-2, 0.1, 0.5]), colors="k", linewidths=0.9)
            L_vec = 0.78 * half
            for u, col, ls in ((rh, col_R, "-"), (th, col_T, "--")):
                pu = np.array([u @ maj, u @ mnr])
                # Crisp white casing + directional arrowhead showing the positive (+v_R / +v_T) direction
                a2.plot([-L_vec * pu[0], L_vec * pu[0]], [-L_vec * pu[1], L_vec * pu[1]], color="w", ls="-", lw=2.6, alpha=0.88, zorder=4)
                a2.plot([-L_vec * pu[0], L_vec * pu[0]], [-L_vec * pu[1], L_vec * pu[1]], color=col, ls=ls, lw=1.4, zorder=5)
                a2.annotate(
                    "",
                    xy=(L_vec * 1.04 * pu[0], L_vec * 1.04 * pu[1]),
                    xytext=(L_vec * 0.72 * pu[0], L_vec * 0.72 * pu[1]),
                    arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": col, "mutation_scale": 10},
                    zorder=6,
                )
            a2.set_xlim(-1.02 * half, 1.02 * half)
            a2.set_ylim(-1.02 * half, 1.02 * half)
            a2.set_aspect("equal")
            a2.text(
                0.96,
                0.94,
                rf"$R={S['R'][idx]:.0f}''$",
                transform=a2.transAxes,
                ha="right",
                va="top",
                fontsize=13.0,
                bbox={"fc": "white", "ec": "none", "alpha": 0.94, "pad": 1.4},
                zorder=20,
            )
            if j == 0:
                a2.set_ylabel(f"{ytag} 2D\n" + r"$v_{\rm min}$ (km s$^{-1}$)")
            else:
                a2.set_yticklabels([])
            a2.set_xlabel(r"$v_{\rm maj}$ (km s$^{-1}$)")

            am = ax[base_r + 1, j]
            for (D_proj, M_proj, E_proj), mk, col, ls, filled in (
                (m_pair[0], "o", col_R, "-", True),
                (m_pair[1], "s", col_T, "--", False),
            ):
                am.errorbar(cc, D_proj, E_proj, fmt=mk, color=col, mec="k", mfc=col if filled else "w", ms=4.2, capsize=0, lw=0.8, zorder=4)
                am.plot(cc, M_proj, color=col, ls=ls, lw=1.7, zorder=5)
            am.text(0.96, 0.94, rf"$R={S['R'][idx]:.0f}''$", transform=am.transAxes, ha="right", va="top", fontsize=13.0)
            am.set_xlim(-0.84 * half, 0.84 * half)
            am.set_ylim(0.0, ytop_m)
            if j == 0:
                am.set_ylabel(f"{ytag} $R,T$\nBin prob.")
            else:
                am.set_yticklabels([])
            am.set_xlabel(r"$v_R, v_T$ (km s$^{-1}$)")

    handles = [
        plt.Line2D([], [], color=fs.DATASET_COLOR["muse"], marker="o", mec="k", ls="none", label="MUSE LOS data (points)"),
        plt.Line2D([], [], color=fs.DATASET_COLOR["rvs"], marker="D", mec="k", ls="none", label=r"\textit{Gaia} DR4 RVS data (points)"),
        plt.Line2D([], [], color=col_R, marker="o", mec="k", ls="-", label=r"PM $v_R$ (pts: data; line: model / $+v_R$ arrow)"),
        plt.Line2D([], [], color=col_T, marker="s", mec="k", mfc="w", ls="--", label=r"PM $v_T$ (pts: data; line: model / $+v_T$ arrow)"),
        plt.Line2D([], [], color="k", lw=1.8, label=r"Best-fit model (curves; 4 contours: $10^{-3},10^{-2},0.1,0.5\times$ peak)"),
        plt.Rectangle((0, 0), 1, 1, fc=plt.cm.Blues(0.55), ec="none", label=r"Observed 2D PM density (log scale, $10^{-3}\text{--}1\times$ peak)"),
    ]
    fs.legend_above(fig, ncol=2, handles=handles, labels=[h.get_label() for h in handles])

    fs.letters(ax.flat, on_map=True)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
