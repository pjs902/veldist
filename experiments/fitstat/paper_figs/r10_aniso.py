"""Paper figure r10: 1D radial dispersion profiles and projected proper-motion anisotropy vs. model.

usage: python r10_aniso.py PACK_DIR MODEL_HISTS.npz TAG [OUT_NAME] [OUTER_DIR] [CMC_TAG]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Panel (a): Radial velocity dispersions (MUSE LOS, Gaia DR4 RVS LOS, HST PM sigma_T/sigma_R,
           Gaia DR4 PM sigma_T/sigma_R) compared against Flagship IMBH and No-IMBH CMC models.
Panel (b): Projected proper-motion anisotropy sigma_T / sigma_R across all PM datasets vs. models.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import los_moments, pm_moments  # noqa: E402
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

    fig, axes = plt.subplots(1, 2, figsize=(fs.WIDE, 5.4), layout="constrained", sharex=True)
    ax0, ax1 = axes[0], axes[1]

    def _ratio_prof(mom: dict[str, np.ndarray], g: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r, st, et = mean_err(mom["R"], mom["st"], g)
        _, sr, er = mean_err(mom["R"], mom["sr"], g)
        q = st / sr
        return r, q, q * np.hypot(et / st, er / sr)

    hst_edges = np.array([0.0, 10.0, 18.0, 28.0, 42.0, 62.0, 88.0, 120.0, 155.0, 195.0, 240.0, 320.0])

    # --- Panel (a): 1D radial velocity dispersion profiles (data vs Flagship IMBH & No-IMBH CMC) ---
    for s, fn, col, mk, lab in (
        ("veldist", "veldist_kinematics.ecsv", fs.DATASET_COLOR["muse"], "o", r"$\sigma_{\rm LOS}$ (MUSE)"),
        ("rvs", "rvs_veldist_kinematics.ecsv", fs.DATASET_COLOR["rvs"], "D", r"$\sigma_{\rm LOS}$ (\textit{Gaia} DR4 RVS)"),
    ):
        ecsv = fs.uses(pack / fn)
        d = los_moments(ecsv, z[f"{s}|data"])
        m = los_moments(ecsv, z[f"{s}|model|{tag}"])
        g = annuli(d["R"], 14) if s == "veldist" else annuli(d["R"], 5, min_bins=4)
        r, sd, ed = mean_err(d["R"], d["s"], g)
        _, sm, _ = mean_err(m["R"], m["s"], g)
        ax0.errorbar(r, sd, ed, ls="none", marker=mk, color=col, mec="k", mfc=col, capsize=0, zorder=4, label=lab)
        ax0.plot(r, sm, color="k", lw=2.0, zorder=5, label=r"Best-fit $\sigma_T, \sigma_{\rm LOS}$" if s == "veldist" else None)
        if cmc_tag and f"{s}|model|{cmc_tag}" in z.files:
            mc = los_moments(ecsv, z[f"{s}|model|{cmc_tag}"])
            _, smc, _ = mean_err(mc["R"], mc["s"], g)
            ax0.plot(r, smc, color=fs.PALETTE["rose"], ls="--", lw=1.6, zorder=6, label=r"No-IMBH Cluster Monte Carlo ($\sigma_T, \sigma_{\rm LOS}$)" if s == "veldist" else None)

    for s, stem, col, lab_t, lab_r in (
        ("hst_pm", "hst_veldist", fs.DATASET_COLOR["hst_pm"], r"$\sigma_T$ (\textit{HST} $F814W<18.5$)", r"$\sigma_R$ (\textit{HST} $F814W<18.5$)"),
        ("gaia_pm", "gaia_veldist", fs.DATASET_COLOR["gaia_pm"], r"$\sigma_T$ (\textit{Gaia} DR4 PM)", r"$\sigma_R$ (\textit{Gaia} DR4 PM)"),
    ):
        npz = fs.uses(pack / f"{stem}_pm_2dhist.npz")
        d = pm_moments(npz, z[f"{s}|data"])
        m = pm_moments(npz, z[f"{s}|model|{tag}"])
        g = annuli(d["R"], edges=hst_edges, min_bins=4) if s == "hst_pm" else annuli(d["R"], 14)
        r, std, etd = mean_err(d["R"], d["st"], g)
        _, srd, erd = mean_err(d["R"], d["sr"], g)
        _, stm, _ = mean_err(m["R"], m["st"], g)
        _, srm, _ = mean_err(m["R"], m["sr"], g)
        ax0.errorbar(r, std, etd, ls="none", marker="s", color=col, mec="k", mfc=col, capsize=0, zorder=4, label=lab_t)
        ax0.errorbar(r, srd, erd, ls="none", marker="^", color=col, mec=col, mew=1.4, mfc="w", capsize=0, zorder=4, label=lab_r)
        ax0.plot(r, stm, color="k", lw=1.9, zorder=5)
        ax0.plot(r, srm, color="k", ls=":", lw=1.8, zorder=5, label=r"Best-fit $\sigma_R$" if s == "hst_pm" else None)
        if cmc_tag and f"{s}|model|{cmc_tag}" in z.files:
            mc = pm_moments(npz, z[f"{s}|model|{cmc_tag}"])
            _, stmc, _ = mean_err(mc["R"], mc["st"], g)
            _, srmc, _ = mean_err(mc["R"], mc["sr"], g)
            ax0.plot(r, stmc, color=fs.PALETTE["rose"], ls="--", lw=1.5, zorder=6)
            ax0.plot(r, srmc, color=fs.PALETTE["rose"], ls=":", lw=1.4, zorder=6)

        # --- Panel (b): Projected PM anisotropy ---
        r_a, qd, ed = _ratio_prof(d, g)
        _, qm, _ = _ratio_prof(m, g)
        ax1.errorbar(
            r_a, qd, ed, ls="none", marker="s", color=col, mec="k", mfc=col, capsize=0, zorder=4,
            label=r"\textit{HST} PM ($F814W<18.5$)" if s == "hst_pm" else r"\textit{Gaia} DR4 PM",
        )
        ax1.plot(r_a, qm, color="k", lw=2.3, zorder=5, label="Best-fit model" if s == "hst_pm" else None)
        if cmc_tag and f"{s}|model|{cmc_tag}" in z.files:
            mc = pm_moments(npz, z[f"{s}|model|{cmc_tag}"])
            _, qmc, _ = _ratio_prof(mc, g)
            ax1.plot(r_a, qmc, color=fs.PALETTE["rose"], ls="--", lw=1.7, zorder=6, label="No-IMBH Cluster Monte Carlo (CMC)" if s == "hst_pm" else None)

    outer_mod_labeled = False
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
            ax1.errorbar(r, qd, ed, ls="none", marker=mk, ms=6.2, color=col, mec="k", mfc=col, capsize=0, zorder=4, label=f"{lab} PM")
            if f"{skey}|model|{tag}" in z.files:
                m_out = pm_moments(p_out, z[f"{skey}|model|{tag}"])
                _, qm_out, _ = _ratio_prof(m_out, g)
                # Slight +4% horizontal dodge so open model markers remain cleanly distinguishable from filled data
                ax1.plot(
                    r * 1.04, qm_out, ls="none", marker=mk, ms=7.8 if mk == "P" else 6.4, mfc="w", mec="k", mew=1.6, zorder=8,
                    label=None if outer_mod_labeled else "Best-fit on outer fields (matching open shapes)",
                )
                outer_mod_labeled = True

    ax0.set_ylim(4.0, 24.5)
    ax0.set_yticks([5, 10, 15, 20])
    ax0.set_ylabel(r"Velocity dispersion (km s$^{-1}$)")
    ax0.legend(frameon=False, loc="lower left", ncol=2, fontsize=8.4, columnspacing=0.7, handletextpad=0.35)

    ax1.axhline(1.0, color="k", lw=0.9)
    ax1.set_ylim(0.76, 1.22)
    ax1.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2])
    ax1.set_ylabel(r"Projected PM anisotropy $\sigma_T / \sigma_R$")
    ax1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.90), ncol=2, fontsize=8.4, columnspacing=0.7, handletextpad=0.35)

    for a in axes:
        fs.mark_rhl(a, y_frac=0.96, ha="left")
        a.set_xscale("log")
        a.set_xlim(4.0, 2600.0)
        a.set_xlabel(r"Projected radius $R$ (arcsec)")
        fs.add_pc_top_axis(a, label=r"Projected radius $R$ (pc)")

    fs.letters(axes)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf}")


if __name__ == "__main__":
    main()
