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
        ("joint_cusp_185", r"Joint 5D GP ($F814W<18.5$, cusp DF)", fs.PALETTE["blue"], "-", 2.3),
        ("joint_cusp_195", r"Joint 5D GP ($F814W<19.5$, cusp DF)", fs.PALETTE["orange"], "-", 1.9),
        ("joint_floor_185", r"Joint 5D GP (DF-free bound floor)", fs.PALETTE["teal"], "-.", 1.9),
        ("cal_bulk_185", r"7-set bulk + central $D$ only", fs.PALETTE["grey"], "--", 1.7),
    ]
    ax[0].fill_between(m, p16, p84, color=fs.PALETTE["blue"], alpha=0.14, lw=0, zorder=1, label=r"5D GP + mock epistemic (68\%)")

    mb = summ["pocomc_5d"]["joint_cusp_185"]["m_bh"]
    pdf_main = _kde_reflected(np.asarray(z["samples_joint_cusp_185"], float)[:, 0] / 1e4, m, lo=0.0, hi=5.5, bw=0.16)
    in68 = (m >= mb["lo68"] / 1e4) & (m <= mb["hi68"] / 1e4)
    ax[0].fill_between(m[in68], 0.0, pdf_main[in68], color=fs.PALETTE["blue"], alpha=0.28, lw=0, zorder=2)

    ymax = float(max(np.max(p84), np.max(pdf_main)))
    for key, lab, col, ls, lw in specs:
        s_m = np.asarray(z[f"samples_{key}"], float)[:, 0] / 1e4
        bw = 0.24 if key == "cal_bulk_185" else 0.16
        y = _kde_reflected(s_m, m, lo=0.0, hi=5.5, bw=bw)
        ymax = max(ymax, float(np.max(y)))
        ax[0].plot(m, y, color=col, ls=ls, lw=lw, label=lab, zorder=4 if key == "joint_cusp_185" else 3)

    ax[0].axvline(mb["median"] / 1e4, color=fs.PALETTE["blue"], ls=":", lw=1.3, zorder=3)
    ax[0].set_xlim(0.0, 5.5)
    ax[0].set_ylim(0.0, min(1.25, ymax * 1.18))
    ax[0].set_xticks([0, 1, 2, 3, 4, 5])
    ax[0].set_xlabel(r"$M_{\rm IMBH}$ ($10^4\,M_\odot$)")
    ax[0].set_ylabel("Posterior density " + r"$p(M_{\rm IMBH}\mid\mathrm{data})$" + "\n" + r"[$(10^4\,M_\odot)^{-1}$]")
    ax[0].legend(frameon=False, loc="upper right", fontsize=9.8)

    # Panel (b): Exact 4D-nuisance-marginalized Delta(-2 ln L)(M) (zero empty-tail KDE artifacts!)
    for key, lab, col, ls, lw in specs:
        dll = np.asarray(z[f"marg_dll_{key}"], float)
        ax[1].plot(m, dll, color=col, ls=ls, lw=lw, label=lab, zorder=4 if key == "joint_cusp_185" else 3)

    # Epistemic 16-84% band on Delta(-2 ln L) where density is well supported (p > 1e-3 * p_max)
    ep_dll = np.full_like(ep_pdfs, np.nan)
    for k in range(len(ep_pdfs)):
        pk = ep_pdfs[k]
        pmax = max(float(np.max(pk)), 1e-300)
        ok = pk >= 1e-3 * pmax
        ep_dll[k, ok] = -2.0 * np.log(pk[ok] / pmax)
    valid = np.sum(np.isfinite(ep_dll), axis=0) >= int(0.8 * len(ep_pdfs))
    if np.any(valid):
        d16 = np.nanpercentile(ep_dll[:, valid], 16, axis=0)
        d84 = np.nanpercentile(ep_dll[:, valid], 84, axis=0)
        ax[1].fill_between(m[valid], d16, d84, color=fs.PALETTE["blue"], alpha=0.16, lw=0, zorder=1)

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
        r"$q$",
    ]
    lims = [(0.0, 5.5), (0.6, 5.2), (32.0, 143.0), (2.05, 2.45), (0.34, 0.54)]
    n = 5
    fig, axes = plt.subplots(n, n, figsize=(fs.WIDE * 1.0, fs.WIDE * 0.96), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.06, w_pad=0.06, hspace=0.05, wspace=0.05)
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            ax.tick_params(labelsize=10.5)
            if i == j:
                bins = np.linspace(lims[i][0], lims[i][1], 28)
                ax.hist(samps_g[:, i], bins=bins, density=True, histtype="step", color=fs.PALETTE["grey"], ls="--", lw=1.4, label="7-set outer GP")
                ax.hist(samps_f[:, i], bins=bins, density=True, histtype="step", color=fs.PALETTE["teal"], ls="-.", lw=1.6, label="Joint (bound floor)")
                ax.hist(samps_j[:, i], bins=bins, density=True, histtype="stepfilled", color=fs.PALETTE["blue"], alpha=0.25, lw=0)
                ax.hist(samps_j[:, i], bins=bins, density=True, histtype="step", color=fs.PALETTE["blue"], lw=2.0, label="Joint (cusp DF)")
                q16, q50, q84 = np.percentile(samps_j[:, i], [16, 50, 84])
                ax.axvline(q50, color=fs.PALETTE["blue"], lw=1.3)
                ax.axvline(q16, color=fs.PALETTE["blue"], ls=":", lw=1.1)
                ax.axvline(q84, color=fs.PALETTE["blue"], ls=":", lw=1.1)
                fmt = ".2f" if i != 2 else ".0f"
                ax.set_title(rf"${q50:{fmt}}_{{-{q50-q16:{fmt}}}}^{{+{q84-q50:{fmt}}}}$", fontsize=12.0, pad=9)
                ax.set_xlim(lims[i])
                ax.set_yticks([])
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
                    ax.contour(xc, yc, H_g, levels=[lvls_g[1]], colors=[fs.PALETTE["grey"]], linestyles=["--"], linewidths=[1.1])
                ax.scatter(X_tr[:, j], X_tr[:, i], s=10, color="k", alpha=0.35, lw=0, zorder=5)
                ax.set_xlim(lims[j])
                ax.set_ylim(lims[i])

            if i < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j], fontsize=12.5)
            if j > 0 or i == 0:
                if i != j:
                    ax.set_yticklabels([])
            else:
                ax.set_ylabel(labels[i], fontsize=12.5)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper right",
        bbox_to_anchor=(0.96, 0.95),
        frameon=False,
        fontsize=13.0,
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
