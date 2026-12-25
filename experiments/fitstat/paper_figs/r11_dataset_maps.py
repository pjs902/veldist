"""Paper figure r11: unstretched data, model, and data-minus-model sky maps for one dataset.

usage: python r11_dataset_maps.py PACK_DIR MODEL_HISTS.npz TAG SET [OUT_NAME]
       SET in {veldist, rvs, hst_pm, gaia_pm}
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import binmap, fill_holes, los_moments, pm_moments  # noqa: E402

STEM_MAP = {"veldist": "veldist", "rvs": "rvs_veldist", "hst_pm": "hst_veldist", "gaia_pm": "gaia_veldist"}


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
        Q = [("mt", r"\mu_T"), ("mr", r"\mu_R"), ("st", r"\sigma_T"), ("sr", r"\sigma_R")]

    xe, ye, b = binmap(pack, stem)
    b = fill_holes(b)
    used = np.argwhere(b > 0)
    pad = 0.04 * max(xe[-1] - xe[0], ye[-1] - ye[0])
    xlo, xhi = xe[used[:, 0].min()] - pad, xe[used[:, 0].max() + 1] + pad
    ylo, yhi = ye[used[:, 1].min()] - pad, ye[used[:, 1].max() + 1] + pad

    fig_h = 9.4 if len(Q) == 2 else 17.6
    fig, ax = plt.subplots(len(Q), 3, figsize=(fs.WIDE, fig_h), layout="constrained", squeeze=False)

    def draw(a, val, cmap, lo, hi, label, ticks):
        v = np.full(b.shape, np.nan)
        v[b > 0] = val[b[b > 0] - 1]
        im = a.pcolormesh(xe, ye, np.ma.masked_invalid(v.T), cmap=cmap, vmin=lo, vmax=hi, shading="flat", rasterized=True)
        a.set_xlim(xhi, xlo)  # East to the left
        a.set_ylim(ylo, yhi)
        a.set_aspect("equal")
        cb = fig.colorbar(im, ax=a, location="top", pad=0.03, fraction=0.055, ticks=ticks)
        cb.set_label(label)

    stats = {}
    for r, (q, lab) in enumerate(Q):
        d_val, m_val = D[q], M[q]
        if q.startswith("s"):
            lo_raw, hi_raw = np.nanpercentile(d_val, [2, 98])
            lo, hi, ticks = _nice_seq_ticks(float(lo_raw), float(hi_raw))
            cm = "viridis"
        else:
            lim_raw = float(np.nanpercentile(np.abs(d_val), 98))
            hi, ticks = _nice_sym_ticks(max(lim_raw, 1.0))
            lo, cm = -hi, "PuOr_r"

        draw(ax[r, 0], d_val, cm, lo, hi, rf"${lab}$ data (km s$^{{-1}}$)", ticks)
        draw(ax[r, 1], m_val, cm, lo, hi, rf"${lab}$ model (km s$^{{-1}}$)", ticks)

        res = d_val - m_val
        rlim_raw = float(np.nanpercentile(np.abs(res), 98))
        rhi, rticks = _nice_sym_ticks(max(rlim_raw, 0.8))
        draw(ax[r, 2], res, "PuOr_r", -rhi, rhi, rf"$\Delta {lab}$ (km s$^{{-1}}$)", rticks)

        med = float(np.nanmedian(res))
        rms = float(np.sqrt(np.nanmean(res**2)))
        stats[q] = (med, rms)
        ax[r, 2].text(
            0.97,
            0.03,
            rf"med ${med:+.2f}$, rms ${rms:.2f}$",
            transform=ax[r, 2].transAxes,
            ha="right",
            va="bottom",
            fontsize=10.5,
            bbox={"fc": "white", "ec": "none", "alpha": 0.78, "pad": 1.0},
            zorder=20,
        )
        ax[r, 0].set_ylabel(r"$y$ North (arcsec)")
        ax[r, 1].set_yticklabels([])
        ax[r, 2].set_yticklabels([])

    for a in ax[-1]:
        a.set_xlabel(r"$x$ East (arcsec)")
    for row in ax[:-1]:
        for a in row:
            a.set_xticklabels([])

    fs.letters(ax.flat, on_map=True)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | {stats}")


if __name__ == "__main__":
    main()
