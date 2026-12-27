"""Paper figure r6_gp: 1D marginalized GP posterior over M_IMBH and 5D GP corner plot (v2 — audited).

usage: python r6_gp_posteriors.py GP_POSTERIORS.npz GP_SUMMARY.json [OUT_PREFIX]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Fixes applied:
  - Noise-free 5D epistemic marginalization band (no gaussian_filter blur, no 1D-ridge mismatch).
  - Exact bandwidth weighted reflected KDE (no boundary-mirroring bandwidth inflation).
  - Panel (b) plots exact 4D-nuisance-marginalized Delta(-2 ln L)(M) (no empty-tail KDE artifacts).
  - Correct SDSS-r label Upsilon_r (M_sun / L_{sun,r}) instead of M/L_V.
  - Corner plot overlays Joint GP (cusp DF), Joint GP (DF-free bound floor), and 7-set outer bulk GP.
  - Proper provenance tracking for both r6_gp_posterior.json and r6_gp_corner.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402


def _contour_levels(h: np.ndarray, fracs: tuple[float, ...] = (0.68, 0.95)) -> list[float]:
    flat = np.sort(h.ravel())[::-1]
    cs = np.cumsum(flat)
    cs /= max(float(cs[-1]), 1e-300)
    lvls = [float(flat[min(int(np.searchsorted(cs, f)), len(flat) - 1)]) for f in fracs]
    return sorted(set(lvls))


def _kde_reflected(samples: np.ndarray, grid: np.ndarray, lo: float = 0.0, hi: float = 6.0, bw: float = 0.16) -> np.ndarray:
    """Exact boundary-reflected Gaussian KDE on [lo, hi] with true bandwidth bw (zero inflation)."""
    s = np.asarray(samples, dtype=np.float64)
    d0 = (grid[:, None] - s[None, :]) / bw
    d_lo = (grid[:, None] - (2.0 * lo - s[None, :])) / bw
    d_hi = (grid[:, None] - (2.0 * hi - s[None, :])) / bw
    y = np.mean(np.exp(-0.5 * d0 * d0) + np.exp(-0.5 * d_lo * d_lo) + np.exp(-0.5 * d_hi * d_hi), axis=1)
    y = np.maximum(y, 0.0)
    y /= np.trapezoid(y, grid)
    return y


def make_1d_figure(z: np.lib.npyio.NpzFile, summ: dict, out_name: str, npz_path: Path, summ_path: Path) -> Path:
    fs.reset_inputs()
    fs.uses(npz_path)
    fs.uses(summ_path)

    m = np.asarray(z["m_grid"], float) / 1e4  # 10^4 Msun
    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDE, 5.2), layout="constrained")

    # Noise-free 5D importance-reweighted epistemic draws (convert units from Msun^-1 to (10^4 Msun)^-1)
    ep_pdfs = np.asarray(z["ep5d_joint_cusp_185_pdfs"], float) * 1e4
    p16, p84 = np.percentile(ep_pdfs, [16, 84], axis=0)

    specs = [
        ("joint_cusp_185", r"Flat-core 5D GP + fast stars ($F814W<18.5$, cusp DF)", fs.PALETTE["blue"], "-", 2.3),
        ("joint_cusp_195", r"Flat-core 5D GP + fast stars ($F814W<19.5$, cusp DF)", fs.PALETTE["orange"], "-", 1.9),
        ("joint_floor_185", r"Flat-core 5D GP + fast stars ($v<v_{\rm esc}$ floor)", fs.PALETTE["teal"], "-.", 1.9),
        ("cal_bulk_185", r"Flat-core 5D GP bulk only (no fast stars)", fs.PALETTE["grey"], "--", 1.7),
    ]
    ax[0].fill_between(m, p16, p84, color="0.72", alpha=0.35, lw=0, zorder=1, label=r"GP + mock epistemic (68\%, blue curve)")

    mb = summ["pocomc_5d"]["joint_cusp_185"]["m_bh"]
    pdf_main = _kde_reflected(np.asarray(z["samples_joint_cusp_185"], float)[:, 0] / 1e4, m, lo=0.0, hi=5.5, bw=0.16)
    in68 = (m >= mb["lo68"] / 1e4) & (m <= mb["hi68"] / 1e4)
    ax[0].fill_between(m[in68], 0.0, pdf_main[in68], color=fs.PALETTE["blue"], alpha=0.25, lw=0, zorder=2, label=r"68\% credible interval (blue curve)")

    ymax = float(max(np.max(p84), np.max(pdf_main)))
    for key, lab, col, ls, lw in specs:
        s_m = np.asarray(z[f"samples_{key}"], float)[:, 0] / 1e4
        bw = 0.24 if key == "cal_bulk_185" else 0.16
        y = _kde_reflected(s_m, m, lo=0.0, hi=5.5, bw=bw)
        ymax = max(ymax, float(np.max(y)))
        ax[0].plot(m, y, color=col, ls=ls, lw=lw, label=lab, zorder=4 if key == "joint_cusp_185" else 3)

    med_m = mb["median"] / 1e4
    y_top0 = ymax * 1.62
    ax[0].plot([med_m, med_m], [0.0, ymax * 1.04], color=fs.PALETTE["blue"], ls=":", lw=1.4, zorder=3)
    ax[0].text(
        med_m - 0.14, ymax * 0.94,
        "Median\n" + rf"${med_m:.2f}\times 10^4\,M_\odot$",
        color=fs.PALETTE["blue"], fontsize=10.5, ha="right", va="top",
        bbox={"fc": "white", "ec": "none", "alpha": 0.90, "pad": 1.2}, zorder=6,
    )
    ax[0].set_xlim(0.0, 5.5)
    ax[0].set_ylim(0.0, y_top0)
    ax[0].set_xticks([0, 1, 2, 3, 4, 5])
    ax[0].set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    ax[0].set_ylabel("Marginal posterior " + r"$p(M_{\rm IMBH}\mid\mathrm{data})$" + "\n" + r"($(10^4\,M_\odot)^{-1}$)")
    leg0 = ax[0].legend(frameon=True, facecolor="white", framealpha=0.96, edgecolor="none", loc="upper right", fontsize=8.4)
    leg0.set_zorder(15)

    # Panel (b): Exact 4D-nuisance-marginalized Delta(-2 ln L)(M) (zero empty-tail KDE artifacts!)
    for key, lab, col, ls, lw in specs:
        dll = np.asarray(z[f"marg_dll_{key}"], float)
        ax[1].plot(m, dll, color=col, ls=ls, lw=lw, label=lab, zorder=4 if key == "joint_cusp_185" else 3)

    # Epistemic 16-84% band on Delta(-2 ln L) cleanly extending across the full plotted y <= 22 range
    ep_dll = np.full_like(ep_pdfs, np.nan)
    for k in range(len(ep_pdfs)):
        pk = ep_pdfs[k]
        pmax = max(float(np.max(pk)), 1e-300)
        ok = pk >= 1e-6 * pmax
        ep_dll[k, ok] = -2.0 * np.log(pk[ok] / pmax)
    valid = np.sum(np.isfinite(ep_dll), axis=0) >= int(0.5 * len(ep_pdfs))
    if np.any(valid):
        d16 = np.nanpercentile(ep_dll[:, valid], 16, axis=0)
        d84 = np.nanpercentile(ep_dll[:, valid], 84, axis=0)
        ax[1].fill_between(m[valid], d16, np.minimum(d84, 24.0), color="0.72", alpha=0.35, lw=0, zorder=1)

    for lvl, txt in ((1.0, r"$1\sigma$"), (4.0, r"$2\sigma$"), (9.0, r"$3\sigma$")):
        ax[1].axhline(lvl, color="0.55", ls=":", lw=0.9, zorder=1)
        ax[1].text(5.42, lvl + 0.35, txt, ha="right", va="bottom", color="0.35", fontsize=10.5)
    ax[1].text(
        0.52, 0.96,
        r"Same 4 flat-core sBH 5D GP models" + "\n"
        + r"Grey band: 68\% GP + mock epistemic (blue curve)",
        transform=ax[1].transAxes, ha="center", va="top", fontsize=9.6, color="0.22",
        bbox={"fc": "white", "ec": "none", "alpha": 0.94, "pad": 1.6}, zorder=10,
    )
    ax[1].set_xlim(0.0, 5.5)
    ax[1].set_ylim(-0.5, 22.0)
    ax[1].set_xticks([0, 1, 2, 3, 4, 5])
    ax[1].set_yticks([0, 5, 10, 15, 20])
    ax[1].set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    ax[1].set_ylabel(r"Marginalized $\Delta(-2\ln\mathcal{L})$")

    fs.letters(list(ax))
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    return pdf


def make_corner_figure(z: np.lib.npyio.NpzFile, summ: dict, out_name: str, npz_path: Path, summ_path: Path) -> Path:
    fs.reset_inputs()
    fs.uses(npz_path)
    fs.uses(summ_path)

    samps_j = np.asarray(z["samples_joint_cusp_185"], float).copy()
    samps_f = np.asarray(z["samples_joint_floor_185"], float).copy()
    samps_g = np.asarray(z["samples_global_7set_temp"], float).copy()
    X_tr = np.asarray(z["X_g1"], float).copy()

    # Scale M_IMBH to 10^4 Msun and rscale_sbh to arcsec (a_sBH = 92" * rscale)
    for arr in (samps_j, samps_f, samps_g, X_tr):
        arr[:, 0] /= 1e4
        arr[:, 2] *= 92.0

    labels = [
        r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)",
        r"$M_{\rm sBH}$ ($10^5\,M_\odot$)",
        r"$a_{\rm sBH}$ (arcsec)",
        r"$\Upsilon_r$ ($M_\odot/L_{\odot,r}$)",
        r"Intrinsic flattening $q$",
    ]
    units_hdr = [r"\times 10^4\,M_\odot", r"\times 10^5\,M_\odot", r"\,\mathrm{arcsec}", r"\,M_\odot/L_{\odot,r}", r""]
    q_min_mge = float(z["q_min_mge"]) if "q_min_mge" in z.files else float(summ.get("q_min_mge", 0.76621))
    q_lim = (0.485, 0.630) if q_min_mge > 0.79 else (0.34, 0.54)
    q_ref = 0.5600 if q_min_mge > 0.79 else 0.4477
    lims = [(0.0, 5.5), (0.6, 5.2), (32.0, 143.0), (2.05, 2.45), q_lim]
    n = 5
    fig, axes = plt.subplots(n, n, figsize=(fs.WIDE * 1.0, fs.WIDE * 0.96), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.06, w_pad=0.06, hspace=0.05, wspace=0.05)
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            ax.tick_params(labelsize=11.0, top=True, right=True)
            if i == j:
                bins = np.linspace(lims[i][0], lims[i][1], 28)
                hg, _, _ = ax.hist(samps_g[:, i], bins=bins, density=True, histtype="step", color="0.45", ls=":", lw=1.6, label=r"Flat-core outer GP ($R>30''$ only)")
                hf, _, _ = ax.hist(samps_f[:, i], bins=bins, density=True, histtype="step", color=fs.PALETTE["teal"], ls="-.", lw=1.6, label="Joint: bulk + fast stars (bound floor)")
                ax.hist(samps_j[:, i], bins=bins, density=True, histtype="stepfilled", color=fs.PALETTE["blue"], alpha=0.25, lw=0)
                hj, _, _ = ax.hist(samps_j[:, i], bins=bins, density=True, histtype="step", color=fs.PALETTE["blue"], lw=2.0, label="Joint: bulk + fast stars (cusp DF)")
                ymax_h = float(max(np.max(hg), np.max(hf), np.max(hj)))
                ax.set_ylim(0.0, ymax_h * 1.18)
                q16, q50, q84 = np.percentile(samps_j[:, i], [16, 50, 84])
                ax.axvline(q50, color=fs.PALETTE["blue"], lw=1.3)
                ax.axvline(q16, color=fs.PALETTE["blue"], ls=":", lw=1.1)
                ax.axvline(q84, color=fs.PALETTE["blue"], ls=":", lw=1.1)
                fmt = ".2f" if i != 2 else ".0f"
                val_tex = rf"{q50:{fmt}}_{{-{q50-q16:{fmt}}}}^{{+{q84-q50:{fmt}}}}"
                ax.set_title(rf"${val_tex}{units_hdr[i]}$", fontsize=11.0, pad=9)
                ax.set_xlim(lims[i])
                ax.set_yticks([])
                if i == 2:
                    ax.set_xticks([50, 75, 100, 125])
            else:
                H_j, xe, ye = np.histogram2d(samps_j[:, j], samps_j[:, i], bins=32, range=[lims[j], lims[i]])
                H_j = gaussian_filter(H_j.T, sigma=1.1)
                xc = 0.5 * (xe[:-1] + xe[1:])
                yc = 0.5 * (ye[:-1] + ye[1:])
                lvls = _contour_levels(H_j, (0.68, 0.95))
                if len(lvls) >= 2:
                    ax.contourf(xc, yc, H_j, levels=[lvls[0], lvls[1], H_j.max() * 1.1], colors=[fs.PALETTE["blue"], fs.PALETTE["blue"]], alpha=[0.18, 0.36])
                    ax.contour(xc, yc, H_j, levels=lvls, colors=[fs.PALETTE["blue"]], linewidths=[1.15, 1.9])
                H_f, _, _ = np.histogram2d(samps_f[:, j], samps_f[:, i], bins=32, range=[lims[j], lims[i]])
                H_f = gaussian_filter(H_f.T, sigma=1.1)
                lvls_f = _contour_levels(H_f, (0.68, 0.95))
                if len(lvls_f) >= 2:
                    ax.contour(xc, yc, H_f, levels=[lvls_f[1]], colors=[fs.PALETTE["teal"]], linestyles=["-."], linewidths=[1.3])
                H_g, _, _ = np.histogram2d(samps_g[:, j], samps_g[:, i], bins=32, range=[lims[j], lims[i]])
                H_g = gaussian_filter(H_g.T, sigma=1.1)
                lvls_g = _contour_levels(H_g, (0.68, 0.95))
                if len(lvls_g) >= 2:
                    ax.contour(xc, yc, H_g, levels=[lvls_g[1]], colors=["0.45"], linestyles=[":"], linewidths=[1.3])
                ax.scatter(X_tr[:, j], X_tr[:, i], s=10, color="0.35", alpha=0.45, lw=0, zorder=5)
                flag_pt = [3.0, 1.976, 80.0, 2.30, q_ref]
                ax.scatter([flag_pt[j]], [flag_pt[i]], s=95, marker="*", color="k", edgecolors="w", linewidths=0.6, zorder=8)
                ax.set_xlim(lims[j])
                ax.set_ylim(lims[i])
                if j == 2:
                    ax.set_xticks([50, 75, 100, 125])
                if i == 2:
                    ax.set_yticks([50, 75, 100, 125])

            if i < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j], fontsize=13.0)
            if j > 0 or i == 0:
                if i != j:
                    ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[i], fontsize=13.0)

    inc = summ.get("pocomc_5d", {}).get("joint_cusp_185", {}).get("inc_deg")
    inc_txt = (
        rf"Inferred $i = ({inc['median']:.1f}_{{-{inc['median']-inc['lo68']:.1f}}}^{{+{inc['hi68']-inc['median']:.1f}}})^\circ$ (from $q$ \& MGE)"
        if inc
        else r"Inferred $i \approx 46^\circ$"
    )
    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    handles.extend([
        plt.Line2D([], [], marker="o", ls="none", ms=4.5, color="0.35", alpha=0.6, label=f"5D GP training grid ({len(X_tr)} models)"),
        plt.Line2D([], [], marker="*", ls="none", ms=11.0, color="k", mec="w", mew=0.5, label="Reference grid model"),
        plt.Line2D([], [], color=fs.PALETTE["blue"], lw=1.6, label=r"Blue: 68\% \& 95\% CI; green/grey: 68\%"),
        plt.Line2D([], [], color="none", label=r"Headers/lines: blue Joint medians \& 68\% CI"),
        plt.Line2D([], [], color="none", label=inc_txt),
    ])
    leg_labels = [h.get_label() for h in handles]
    fig.legend(
        handles,
        leg_labels,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.96),
        frameon=False,
        fontsize=12.0,
    )
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    return pdf


def main() -> None:
    npz_path = Path(sys.argv[1])
    summ_path = Path(sys.argv[2])
    prefix = sys.argv[3] if len(sys.argv) > 3 else "r6_gp"

    z = np.load(npz_path, allow_pickle=True)
    summ = json.loads(summ_path.read_text())

    p1 = make_1d_figure(z, summ, f"{prefix}_posterior", npz_path, summ_path)
    p2 = make_corner_figure(z, summ, f"{prefix}_corner", npz_path, summ_path)
    print(f"Saved {p1} and {p2}")


if __name__ == "__main__":
    main()
