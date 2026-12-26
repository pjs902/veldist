"""Paper figure r6_gp: 1D marginalized GP posterior over M_IMBH and 5D GP corner plot.

usage: python r6_gp_posteriors.py GP_POSTERIORS.npz GP_SUMMARY.json [OUT_PREFIX]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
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


def _kde_reflected(samples: np.ndarray, grid: np.ndarray, lo: float = 0.0, hi: float = 5.5, bw: float = 0.16) -> np.ndarray:
    """Boundary-reflected Gaussian KDE on [lo, hi] for smooth, bias-free 1D marginalized posteriors."""
    from scipy.stats import gaussian_kde

    s = np.asarray(samples, dtype=np.float64)
    # Mirror near boundaries so density at M=0 and M=5.5 has zero reflection bias
    aug = np.concatenate([s, 2.0 * lo - s[s < lo + 1.0], 2.0 * hi - s[s > hi - 1.0]])
    kde = gaussian_kde(aug, bw_method=bw / max(float(np.std(s)), 1e-6))
    y = kde(grid)
    y = np.maximum(y, 0.0)
    y /= np.trapezoid(y, grid)
    return y


def make_1d_figure(z: np.lib.npyio.NpzFile, summ: dict, out_name: str) -> Path:
    m = np.asarray(z["m_grid"], float) / 1e4  # 10^4 Msun
    fig, ax = plt.subplots(1, 2, figsize=(fs.WIDE, 5.2), layout="constrained")

    # Smooth latent epistemic draws (filter out pixel-wise WhiteKernel observation jitter)
    dr_raw = np.asarray(z["ep_joint_cusp_185_draws"], float)
    dr_sm = gaussian_filter(dr_raw, sigma=(0.0, 3.0))
    dr_sm -= np.min(dr_sm, axis=1, keepdims=True)
    ep_pdfs = np.exp(-0.5 * dr_sm)
    ep_pdfs /= np.trapezoid(ep_pdfs, m, axis=1)[:, None]
    p16, p84 = np.percentile(ep_pdfs, [16, 84], axis=0)
    d16, d84 = np.percentile(dr_sm, [16, 84], axis=0)

    # Panel (a): True 5D-marginalized pocoMC GP posterior densities p(M_IMBH | data)
    specs = [
        ("joint_cusp_185", r"Joint 5D GP ($F814W<18.5$, cusp DF)", fs.PALETTE["blue"], "-", 2.3),
        ("joint_cusp_195", r"Joint 5D GP ($F814W<19.5$, cusp DF)", fs.PALETTE["orange"], "-", 1.9),
        ("joint_floor_185", r"Joint 5D GP (DF-free bound floor)", fs.PALETTE["teal"], "-.", 1.9),
        ("cal_bulk_185", r"7-set bulk + central $D$ only", fs.PALETTE["grey"], "--", 1.7),
    ]
    ax[0].fill_between(m, p16, p84, color=fs.PALETTE["blue"], alpha=0.14, lw=0, zorder=1, label=r"GP + mock epistemic (68\%)")

    mb = summ["pocomc_5d"]["joint_cusp_185"]["m_bh"]
    pdf_main = _kde_reflected(np.asarray(z["samples_joint_cusp_185"], float)[:, 0] / 1e4, m, bw=0.17)
    in68 = (m >= mb["lo68"] / 1e4) & (m <= mb["hi68"] / 1e4)
    ax[0].fill_between(m[in68], 0.0, pdf_main[in68], color=fs.PALETTE["blue"], alpha=0.28, lw=0, zorder=2)

    pdfs_by_key: dict[str, np.ndarray] = {}
    for key, lab, col, ls, lw in specs:
        s_m = np.asarray(z[f"samples_{key}"], float)[:, 0] / 1e4
        bw = 0.24 if key == "cal_bulk_185" else 0.17
        y = _kde_reflected(s_m, m, bw=bw)
        pdfs_by_key[key] = y
        ax[0].plot(m, y, color=col, ls=ls, lw=lw, label=lab, zorder=4 if key == "joint_cusp_185" else 3)

    ax[0].axvline(mb["median"] / 1e4, color=fs.PALETTE["blue"], ls=":", lw=1.3, zorder=3)
    ax[0].set_xlim(0.0, 5.5)
    ax[0].set_ylim(0.0, 1.08)
    ax[0].set_xticks([0, 1, 2, 3, 4, 5])
    ax[0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax[0].set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    ax[0].set_ylabel(r"Posterior density $p(M_{\rm IMBH}\mid\mathrm{data})$ [$(10^4\,M_\odot)^{-1}$]")
    ax[0].legend(frameon=False, loc="upper right", fontsize=9.8)

    # Panel (b): Effective 5D-marginalized Delta(-2 ln L) = -2 ln(p / p_max) + epistemic 16-84% band
    ax[1].fill_between(m, d16, d84, color=fs.PALETTE["blue"], alpha=0.18, lw=0, zorder=1)
    for key, lab, col, ls, lw in specs:
        y = pdfs_by_key[key]
        with np.errstate(divide="ignore"):
            dll = -2.0 * np.log(np.maximum(y / max(float(y.max()), 1e-300), 1e-12))
        dll -= np.min(dll)
        ax[1].plot(m, dll, color=col, ls=ls, lw=lw, label=lab, zorder=4 if key == "joint_cusp_185" else 3)

    for lvl, txt in ((1.0, r"$1\sigma$"), (4.0, r"$2\sigma$"), (9.0, r"$3\sigma$")):
        ax[1].axhline(lvl, color="0.55", ls=":", lw=0.9, zorder=1)
        ax[1].text(5.42, lvl + 0.35, txt, ha="right", va="bottom", color="0.4", fontsize=9.5)
    ax[1].set_xlim(0.0, 5.5)
    ax[1].set_ylim(-0.5, 22.0)
    ax[1].set_xticks([0, 1, 2, 3, 4, 5])
    ax[1].set_yticks([0, 5, 10, 15, 20])
    ax[1].set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    ax[1].set_ylabel(r"$\Delta(-2\ln\mathcal{L})$")

    fs.letters(list(ax))
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    return pdf


def make_corner_figure(z: np.lib.npyio.NpzFile, summ: dict, out_name: str) -> Path:
    samps_j = np.asarray(z["samples_joint_cusp_185"], float).copy()
    samps_g = np.asarray(z["samples_global_7set_temp"], float).copy()
    X_tr = np.asarray(z["X_g1"], float).copy()

    # Scale M_IMBH to 10^4 Msun and rscale_sbh to arcsec (a_sBH = 92" * rscale)
    for arr in (samps_j, samps_g, X_tr):
        arr[:, 0] /= 1e4
        arr[:, 2] *= 92.0

    labels = [
        r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)",
        r"$M_{\rm sBH}$ ($10^5\,M_\odot$)",
        r"$a_{\rm sBH}$ (arcsec)",
        r"$M/L_V$ ($M_\odot/L_\odot$)",
        r"$q_{\rm stars}$",
    ]
    lims = [(0.0, 5.5), (0.6, 5.2), (32.0, 143.0), (2.15, 2.45), (0.34, 0.54)]
    n = 5
    fig, axes = plt.subplots(n, n, figsize=(fs.WIDE * 0.88, fs.WIDE * 0.85), layout="constrained")
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                bins = np.linspace(lims[i][0], lims[i][1], 28)
                ax.hist(samps_g[:, i], bins=bins, density=True, histtype="step", color=fs.PALETTE["grey"], ls="--", lw=1.4, label="7-set bulk GP")
                ax.hist(samps_j[:, i], bins=bins, density=True, histtype="stepfilled", color=fs.PALETTE["blue"], alpha=0.25, lw=0)
                ax.hist(samps_j[:, i], bins=bins, density=True, histtype="step", color=fs.PALETTE["blue"], lw=1.9, label="Joint GP")
                q16, q50, q84 = np.percentile(samps_j[:, i], [16, 50, 84])
                ax.axvline(q50, color=fs.PALETTE["blue"], lw=1.2)
                ax.axvline(q16, color=fs.PALETTE["blue"], ls=":", lw=1.0)
                ax.axvline(q84, color=fs.PALETTE["blue"], ls=":", lw=1.0)
                fmt = ".2f" if i != 2 else ".0f"
                ax.set_title(rf"${q50:{fmt}}_{{-{q50-q16:{fmt}}}}^{{+{q84-q50:{fmt}}}}$", fontsize=10.5, pad=4)
                ax.set_xlim(lims[i])
                ax.set_yticks([])
                if i == 0:
                    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
            else:
                H_j, xe, ye = np.histogram2d(samps_j[:, j], samps_j[:, i], bins=32, range=[lims[j], lims[i]])
                H_j = gaussian_filter(H_j.T, sigma=1.1)
                xc = 0.5 * (xe[:-1] + xe[1:])
                yc = 0.5 * (ye[:-1] + ye[1:])
                lvls = _contour_levels(H_j, (0.68, 0.95))
                if len(lvls) >= 2:
                    ax.contourf(xc, yc, H_j, levels=[lvls[0], lvls[1], H_j.max() * 1.1], colors=[fs.PALETTE["blue"], fs.PALETTE["blue"]], alpha=[0.18, 0.36])
                    ax.contour(xc, yc, H_j, levels=lvls, colors=[fs.PALETTE["blue"]], linewidths=[1.1, 1.8])
                H_g, _, _ = np.histogram2d(samps_g[:, j], samps_g[:, i], bins=32, range=[lims[j], lims[i]])
                H_g = gaussian_filter(H_g.T, sigma=1.1)
                lvls_g = _contour_levels(H_g, (0.68, 0.95))
                if len(lvls_g) >= 2:
                    ax.contour(xc, yc, H_g, levels=[lvls_g[0]], colors=[fs.PALETTE["grey"]], linestyles=["--"], linewidths=[1.0])
                ax.scatter(X_tr[:, j], X_tr[:, i], s=10, color="k", alpha=0.35, lw=0, zorder=5)
                ax.set_xlim(lims[j])
                ax.set_ylim(lims[i])

            if i < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j], fontsize=10.5)
            if j > 0 or i == 0:
                if i != j:
                    ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[i], fontsize=10.5)

    pdf = fs.save(fig, out_name)
    plt.close(fig)
    return pdf


def main() -> None:
    npz_path = Path(sys.argv[1])
    summ_path = Path(sys.argv[2])
    prefix = sys.argv[3] if len(sys.argv) > 3 else "r6_gp"

    fs.reset_inputs()
    z = np.load(fs.uses(npz_path), allow_pickle=True)
    summ = json.loads(fs.uses(summ_path).read_text())

    p1 = make_1d_figure(z, summ, f"{prefix}_posterior")
    p2 = make_corner_figure(z, summ, f"{prefix}_corner")
    print(f"Saved {p1} and {p2}")


if __name__ == "__main__":
    main()
