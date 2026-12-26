"""Paper figure r10: projected proper-motion anisotropy of the best-fit model against data and outer fields.

usage: python r10_aniso.py PACK_DIR MODEL_HISTS.npz TAG [OUT_NAME] [OUTER_DIR] [CMC_TAG]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import pm_moments  # noqa: E402
from d3_profiles import OUTER, annuli, mean_err  # noqa: E402


def main() -> None:
    pack = Path(sys.argv[1])
    hists_path = Path(sys.argv[2])
    tag = sys.argv[3]
    out_name = sys.argv[4] if len(sys.argv) > 4 else "r10_aniso"
    outer_dir = Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] != "-" else None
    cmc_tag = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != "-" else None

    fs.reset_inputs()
    z = np.load(fs.uses(hists_path), allow_pickle=True)

    fig, ax = plt.subplots(figsize=(fs.COLUMN, 5.0), layout="constrained")

    def _ratio_prof(mom: dict[str, np.ndarray], g: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r, st, et = mean_err(mom["R"], mom["st"], g)
        _, sr, er = mean_err(mom["R"], mom["sr"], g)
        q = st / sr
        return r, q, q * np.hypot(et / st, er / sr)

    for s, stem, col, lab in (
        ("hst_pm", "hst_veldist", fs.DATASET_COLOR["hst_pm"], r"\textit{HST} ($F814W<18.5$)"),
        ("gaia_pm", "gaia_veldist", fs.DATASET_COLOR["gaia_pm"], r"\textit{Gaia} DR4 PM"),
    ):
        npz = fs.uses(pack / f"{stem}_pm_2dhist.npz")
        d = pm_moments(npz, z[f"{s}|data"])
        m = pm_moments(npz, z[f"{s}|model|{tag}"])
        g = annuli(d["R"], 75 if s == "hst_pm" else 14)
        r, qd, ed = _ratio_prof(d, g)
        _, qm, _ = _ratio_prof(m, g)
        ax.errorbar(r, qd, ed, ls="none", marker="s", color=col, mec="k", mfc=col, capsize=0, zorder=4, label=lab)
        ax.plot(r, qm, color="k", lw=2.2, zorder=5, label="Flagship IMBH" if s == "hst_pm" else None)
        if cmc_tag and f"{s}|model|{cmc_tag}" in z.files:
            mc = pm_moments(npz, z[f"{s}|model|{cmc_tag}"])
            _, qmc, _ = _ratio_prof(mc, g)
            ax.plot(r, qmc, color=fs.PALETTE["rose"], ls="--", lw=1.6, zorder=4, label="No-IMBH CMC" if s == "hst_pm" else None)

    if outer_dir is not None and outer_dir.is_dir():
        outer_map = {
            "ziliotto": "ziliotto_pm",
            "scalco_f2f3": "scalco_pm",
            "bellini_f1": "bellini_pm",
        }
        for lab, stem, nper, mk, col in OUTER:
            p_out = outer_dir / f"{stem}_veldist_pm_2dhist.npz"
            if not p_out.exists():
                continue
            skey = outer_map.get(stem, "")
            d_arr = z[f"{skey}|data"] if f"{skey}|data" in z.files else None
            d = pm_moments(fs.uses(p_out), d_arr)
            g = annuli(d["R"], nper, min_bins=min(5, len(d["R"])))
            r, qd, ed = _ratio_prof(d, g)
            ax.errorbar(r, qd, ed, ls="none", marker=mk, color=col, mec="k", mfc=col, capsize=0, zorder=4, label=lab)
            if f"{skey}|model|{tag}" in z.files:
                m_out = pm_moments(p_out, z[f"{skey}|model|{tag}"])
                _, qm_out, _ = _ratio_prof(m_out, g)
                ax.plot(r, qm_out, color="k", lw=1.4, alpha=0.8, zorder=5)
                ax.plot(r, qm_out, ls="none", marker=mk, ms=5.5, mfc="none", mec="k", mew=1.4, zorder=6)

    ax.axhline(1.0, color="k", lw=0.9)
    ax.axvline(287.0, color="0.45", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_xlim(18.0, 2600.0)
    ax.set_ylim(0.76, 1.18)
    ax.set_yticks([0.8, 0.9, 1.0, 1.1])
    ax.set_xlabel(r"Projected radius $R$ (arcsec)")
    ax.set_ylabel(r"$\sigma_T / \sigma_R$")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9.8, columnspacing=0.9, handletextpad=0.4)

    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
