"""Paper figure r1: sky-projected kinematic residuals (data minus best-fit model) on the d2_maps projection.

usage: python r1_residuals.py PACK_DIR MODEL_HISTS.npz TAG [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Uses the four Paper I datasets (MUSE LOS, Gaia DR4 RVS LOS, HST F814W<18.5 PM, Gaia DR4 PM; no LVM).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import binmap, los_moments, panel, pm_moments  # noqa: E402


def _moments(pack: Path, z: np.lib.npyio.NpzFile, set_name: str, tag: str) -> tuple[dict, dict]:
    d_hist = np.asarray(z[f"{set_name}|data"], float)
    m_hist = np.asarray(z[f"{set_name}|model|{tag}"], float)
    if set_name == "veldist":
        p = fs.uses(pack / "veldist_kinematics.ecsv")
        return los_moments(p, d_hist), los_moments(p, m_hist)
    if set_name == "rvs":
        p = fs.uses(pack / "rvs_veldist_kinematics.ecsv")
        return los_moments(p, d_hist), los_moments(p, m_hist)
    stem = "hst_veldist" if set_name == "hst_pm" else "gaia_veldist"
    p = fs.uses(pack / f"{stem}_pm_2dhist.npz")
    return pm_moments(p, d_hist), pm_moments(p, m_hist)


def main() -> None:
    pack = Path(sys.argv[1])
    hists_path = Path(sys.argv[2])
    tag = sys.argv[3]
    out_name = sys.argv[4] if len(sys.argv) > 4 else "r1_residuals"

    fs.reset_inputs()
    z = np.load(fs.uses(hists_path), allow_pickle=True)

    G = {k: binmap(pack, k) for k in ("hst_veldist", "gaia_veldist", "veldist", "rvs_veldist")}
    D, M = {}, {}
    for s in ("veldist", "rvs", "hst_pm", "gaia_pm"):
        if f"{s}|model|{tag}" in z.files:
            D[s], M[s] = _moments(pack, z, s, tag)

    def layers(pairs: list[tuple[str, str]], q: str):
        out = []
        for stem, s in pairs:
            if s in D:
                out.append((*G[stem], D[s][q] - M[s][q]))
        return out

    fig, ax = plt.subplots(2, 3, figsize=(fs.WIDE, 9.6), layout="constrained")
    lim = 3.0
    ticks = [-3, -1.5, 0, 1.5, 3]
    spec = [
        (ax[0, 0], [("rvs_veldist", "rvs"), ("veldist", "veldist")], "v", r"$\Delta v_{\rm LOS}$ (km s$^{-1}$)"),
        (ax[0, 1], [("gaia_veldist", "gaia_pm"), ("hst_veldist", "hst_pm")], "mt", r"$\Delta\mu_T$ (km s$^{-1}$)"),
        (ax[0, 2], [("gaia_veldist", "gaia_pm"), ("hst_veldist", "hst_pm")], "mr", r"$\Delta\mu_R$ (km s$^{-1}$)"),
        (ax[1, 0], [("rvs_veldist", "rvs"), ("veldist", "veldist")], "s", r"$\Delta\sigma_{\rm LOS}$ (km s$^{-1}$)"),
        (ax[1, 1], [("gaia_veldist", "gaia_pm"), ("hst_veldist", "hst_pm")], "st", r"$\Delta\sigma_T$ (km s$^{-1}$)"),
        (ax[1, 2], [("gaia_veldist", "gaia_pm"), ("hst_veldist", "hst_pm")], "sr", r"$\Delta\sigma_R$ (km s$^{-1}$)"),
    ]
    summary = {}
    for a, pairs, q, lab in spec:
        L = layers(pairs, q)
        panel(a, L, "PuOr_r", -lim, lim, lab, ticks)
        vals = np.concatenate([lay[3] for lay in L])
        med = float(np.nanmedian(vals))
        rms = float(np.sqrt(np.nanmean(vals**2)))
        summary[q] = (med, rms)
        a.text(
            0.97,
            0.03,
            rf"med ${med:+.2f}$, rms ${rms:.2f}$",
            transform=a.transAxes,
            ha="right",
            va="bottom",
            fontsize=10.5,
            bbox={"fc": "white", "ec": "none", "alpha": 0.78, "pad": 1.0},
            zorder=20,
        )

    fs.letters(ax.flat, on_map=True)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | {summary}")


if __name__ == "__main__":
    main()
