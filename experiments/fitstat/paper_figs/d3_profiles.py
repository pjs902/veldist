"""Paper figure d3: radial profiles of the binned kinematics -- dispersions, rotation, anisotropy.

usage: python d3_profiles.py PACK_DIR [OUT_NAME] [OUTER_DIR]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Uses the four Paper I datasets (MUSE LOS, Gaia DR4 RVS LOS, HST F814W<18.5 PM, Gaia DR4 PM; no LVM)
plus optional outer HST/JWST external check fields.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import PA_KIN, load, pm_moments  # noqa: E402

OUTER = (
    ("Ziliotto+26", "ziliotto", 15, "v", fs.DATASET_COLOR["ziliotto"]),
    ("Scalco+21", "scalco_f2f3", 7, "^", fs.DATASET_COLOR["scalco"]),
    ("Bellini+18", "bellini_f1", 6, "P", fs.DATASET_COLOR["bellini"]),
)


def annuli(R: np.ndarray, nper: int | None = None, edges: np.ndarray | None = None, min_bins: int = 5) -> list[np.ndarray]:
    if edges is None:
        edges = np.unique(np.quantile(R, np.linspace(0.0, 1.0, max(2, len(R) // (nper or 10) + 1))))
    idx = np.clip(np.digitize(R, edges) - 1, 0, len(edges) - 2)
    return [np.flatnonzero(idx == k) for k in range(len(edges) - 1) if (idx == k).sum() >= min_bins]


def mean_err(R: np.ndarray, val: np.ndarray, groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.array([np.median(R[g]) for g in groups])
    m = np.array([np.nanmean(val[g]) for g in groups])
    e = np.array([np.nanstd(val[g], ddof=1) / np.sqrt(np.isfinite(val[g]).sum()) for g in groups])
    return r, m, e


def amplitude(x: np.ndarray, y: np.ndarray, v: np.ndarray, groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    th_rec = np.radians(90.0 - PA_KIN)
    out = []
    for g in groups:
        A = np.c_[np.cos(np.arctan2(y[g], x[g]) - th_rec), np.ones(len(g))]
        coef, *_ = np.linalg.lstsq(A, v[g], rcond=None)
        s2 = np.sum((v[g] - A @ coef) ** 2) / max(len(g) - 2, 1)
        cov = s2 * np.linalg.inv(A.T @ A)
        out.append((np.median(np.hypot(x[g], y[g])), coef[0], np.sqrt(cov[0, 0])))
    r, a, e = np.array(out).T
    return r, a, e


def main() -> None:
    P = Path(sys.argv[1])
    out_name = sys.argv[2] if len(sys.argv) > 2 else "d3_profiles"
    outer_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    fs.reset_inputs()
    hst, gaia, muse, rvs = load(P)

    fig, ax = plt.subplots(1, 3, figsize=(fs.WIDE, 5.5), layout="constrained", sharex=True)
    gm = annuli(muse["R"], 14)
    gr = annuli(rvs["R"], 5, min_bins=4)
    # Log-spaced inner HST rings reaching all the way down to R ~ 4" (IMBH sphere of influence!)
    hst_edges = np.array([0.0, 10.0, 18.0, 28.0, 42.0, 62.0, 88.0, 120.0, 155.0, 195.0, 240.0, 320.0])
    gh = annuli(hst["R"], edges=hst_edges, min_bins=4)
    gg = annuli(gaia["R"], 14)

    prof: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    # Panel (a): Dispersions
    disp_specs = (
        ("MUSE", muse, gm, "s", "o", fs.DATASET_COLOR["muse"], "-", True, r"$\sigma_{\rm LOS}$ (MUSE)"),
        ("RVS", rvs, gr, "s", "D", fs.DATASET_COLOR["rvs"], "-", True, r"$\sigma_{\rm LOS}$ (\textit{Gaia} DR4 RVS)"),
        ("HST", hst, gh, "st", "s", fs.DATASET_COLOR["hst_pm"], "-", True, r"$\sigma_T$ (\textit{HST} PM)"),
        ("HST", hst, gh, "sr", "^", fs.DATASET_COLOR["hst_pm"], "--", False, r"$\sigma_R$ (\textit{HST} PM)"),
        ("Gaia", gaia, gg, "st", "s", fs.DATASET_COLOR["gaia_pm"], "-", True, r"$\sigma_T$ (\textit{Gaia} DR4 PM)"),
        ("Gaia", gaia, gg, "sr", "^", fs.DATASET_COLOR["gaia_pm"], "--", False, r"$\sigma_R$ (\textit{Gaia} DR4 PM)"),
    )
    for lab, d, g, key, mk, col, ls, filled, legend_lab in disp_specs:
        r, m, e = mean_err(d["R"], d[key], g)
        prof[(lab, key)] = (r, m, e)
        ax[0].errorbar(
            r, m, e, color=col, marker=mk, ls=ls, mec="k" if filled else col, mew=1.2 if filled else 1.5,
            mfc=col if filled else "w", capsize=0, label=legend_lab,
        )

    outer_loaded = []
    if outer_dir is not None and outer_dir.is_dir():
        for lab, stem, nper, mk, col in OUTER:
            p_out = outer_dir / f"{stem}_veldist_pm_2dhist.npz"
            if not p_out.exists():
                continue
            d = pm_moments(fs.uses(p_out))
            g = annuli(d["R"], nper, min_bins=5)
            for key in ("st", "sr"):
                r, m, e = mean_err(d["R"], d[key], g)
                prof[(lab, key)] = (r, m, e)
                is_t = key == "st"
                ax[0].errorbar(
                    r, m, e, color=col, marker=mk, ms=6.2, ls="none", mec="k" if is_t else col, mew=1.1 if is_t else 1.4,
                    mfc=col if is_t else "w", capsize=0,
                    label=rf"{lab} (filled $\sigma_T$, open $\sigma_R$)" if is_t else None,
                )
            outer_loaded.append((lab, mk, col))

    ax[0].set_ylabel(r"Velocity dispersion (km s$^{-1}$)")
    ax[0].set_ylim(4.0, 24.5)
    ax[0].set_yticks([5, 10, 15, 20])
    ax[0].text(
        0.97, 0.83, r"PMs at $d = 5.494$ kpc",
        transform=ax[0].transAxes, ha="right", va="top", fontsize=11.0, color="0.22",
        bbox={"fc": "white", "ec": "none", "alpha": 0.94, "pad": 1.5}, zorder=10,
    )
    ax[0].legend(frameon=False, loc="lower left", fontsize=8.8, handlelength=1.4, ncol=1)

    # Panel (b): Rotation (consistent V_rot,LOS and linear tangential velocity <v_T>)
    for lab, d, g, col, mk, legend_lab in (
        ("MUSE", muse, gm, fs.DATASET_COLOR["muse"], "o", r"$V_{\rm rot,LOS}$ (MUSE)"),
        ("RVS", rvs, gr, fs.DATASET_COLOR["rvs"], "D", r"$V_{\rm rot,LOS}$ (\textit{Gaia} DR4 RVS)"),
    ):
        r, a, e = amplitude(d["x"], d["y"], d["v"], g)
        prof[(lab, "A")] = (r, a, e)
        ax[1].errorbar(r, a, e, color=col, marker=mk, mec="k", mfc=col, capsize=0, label=legend_lab)
    for lab, d, g, col, mk, legend_lab in (
        ("HST", hst, gh, fs.DATASET_COLOR["hst_pm"], "s", r"$\langle v_T\rangle$ (\textit{HST} PM, $+$CCW)"),
        ("Gaia", gaia, gg, fs.DATASET_COLOR["gaia_pm"], "s", r"$\langle v_T\rangle$ (\textit{Gaia} DR4 PM)"),
    ):
        r, m, e = mean_err(d["R"], d["mt"], g)
        prof[(lab, "mt")] = (r, m, e)
        ax[1].errorbar(r, m, e, color=col, marker=mk, mec="k", mfc=col, capsize=0, label=legend_lab)

    ax[1].axhline(0.0, color="k", lw=0.9)
    ax[1].set_ylabel(r"Rotation velocity (km s$^{-1}$)")
    ax[1].set_ylim(-0.6, 10.5)
    ax[1].set_yticks([0, 2, 4, 6, 8, 10])
    ax[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.89), fontsize=9.8)

    # Panel (c): Anisotropy
    for lab, col, legend_lab in (
        ("HST", fs.DATASET_COLOR["hst_pm"], r"$\sigma_T/\sigma_R$ (\textit{HST} PM)"),
        ("Gaia", fs.DATASET_COLOR["gaia_pm"], r"$\sigma_T/\sigma_R$ (\textit{Gaia} DR4 PM)"),
    ):
        r, st, et = prof[(lab, "st")]
        _, sr, er = prof[(lab, "sr")]
        q = st / sr
        ax[2].errorbar(r, q, q * np.hypot(et / st, er / sr), color=col, marker="s", mec="k", mfc=col, capsize=0, label=legend_lab)
    for lab, mk, col in outer_loaded:
        r, st, et = prof[(lab, "st")]
        _, sr, er = prof[(lab, "sr")]
        q = st / sr
        ax[2].errorbar(r, q, q * np.hypot(et / st, er / sr), color=col, marker=mk, mec="k", mfc=col, ls="none", capsize=0, label=rf"{lab} ($\sigma_T/\sigma_R$)")

    r_m, sl, el = prof[("MUSE", "s")]
    rt, st, et = prof[("HST", "st")]
    sti = np.interp(np.log(r_m), np.log(rt), st)
    eti = np.interp(np.log(r_m), np.log(rt), et)
    q_lt = sl / sti
    ax[2].errorbar(
        r_m, q_lt, q_lt * np.hypot(el / sl, eti / sti), color=fs.DATASET_COLOR["muse"], marker="o", mec="k", mfc=fs.DATASET_COLOR["muse"], capsize=0,
        label=r"$\sigma_{\rm LOS}/\sigma_T$ (MUSE/\textit{HST})",
    )
    ax[2].axhline(1.0, color="k", lw=0.9)
    ax[2].set_ylabel(r"Dispersion ratio")
    ax[2].set_ylim(0.75, 1.18)
    ax[2].set_yticks([0.8, 0.9, 1.0, 1.1])
    ax[2].legend(frameon=False, loc="lower left", fontsize=9.2, ncol=1)

    for a in ax:
        a.set_xscale("log")
        a.set_xlim(4.0, 2600.0)
        a.set_xlabel(r"Projected radius $R$ (arcsec)")
        fs.mark_rhl(a, y_frac=0.96, ha="left")
        fs.add_pc_top_axis(a, label=r"Projected radius $R$ (pc)")

    fs.letters(ax)
    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print("saved", pdf)
    for k, (r, m, e) in prof.items():
        print(k, " ".join(f"{ri:.0f}:{mi:.2f}+-{ei:.2f}" for ri, mi, ei in zip(r, m, e, strict=True)))


if __name__ == "__main__":
    main()
