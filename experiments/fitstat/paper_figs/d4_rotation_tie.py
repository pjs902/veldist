"""Paper figure d4: absolute 3D rotation ties across plane-of-sky proper motions and LOS velocities.

usage: python d4_rotation_tie.py DATAPREP_DIR PACK_DIR [OUT_NAME] [MODEL_HISTS.npz] [LVM_AUDIT_NPZ]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
Panel (a): absolute plane-of-sky tangential proper motion <mu_T>(R) tying relative HST fields to Gaia DR4
           and Libralato+18 F1 background galaxies, overlaid with the flagship Schwarzschild model.
Panel (b): line-of-sight rotation amplitude V_rot,LOS(R) along the cluster major axis (PA = 104.3 deg)
           comparing fitted MUSE and Gaia DR4 RVS velocities against unfitted SDSS-V LVM integrated-light
           velocities (with finite-giant shot-noise uncertainties) and the flagship Schwarzschild model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import binmap, los_moments, pm_moments  # noqa: E402
from d3_profiles import annuli, mean_err  # noqa: E402

KMS = 26.0441  # km/s per mas/yr at 5494 pc
RA0, DEC0 = 201.696833, -47.479569  # AvdM10
BULK = np.array([-3.2490, -6.7217])  # Gaia DR4 bulk PM (consistent with pack_p1_final)
LIB, ELIB = np.array([-3.341, -6.557]), np.array([0.028, 0.043])  # Libralato+18 F1
F1 = (201.405500, -47.666722)
PA_MAJ = np.radians(104.3)


def _bin_centroids(pack: Path, stem: str) -> tuple[np.ndarray, np.ndarray]:
    xe, ye, b = binmap(pack, stem)
    xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
    xx, yy = np.meshgrid(xc, yc, indexing="ij")
    n = int(b.max())
    return (
        np.array([xx[b == i].mean() for i in range(1, n + 1)], dtype=float),
        np.array([yy[b == i].mean() for i in range(1, n + 1)], dtype=float),
    )


def _los_rot_profile(
    x: np.ndarray, y: np.ndarray, v: np.ndarray, edges: list[float], dv: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit v = v0 + V_rot * cos(PA - PA_maj) in radial annuli."""
    r = np.hypot(x, y)
    c_maj = (x * np.sin(PA_MAJ) + y * np.cos(PA_MAJ)) / np.maximum(r, 1e-6)
    rm, vm, em = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (r >= a) & (r < b)
        if int(s.sum()) < 3:
            continue
        X = np.column_stack([np.ones(int(s.sum())), c_maj[s]])
        w = 1.0 / np.maximum(dv[s], 0.3) ** 2 if dv is not None else np.ones(int(s.sum()))
        Xw = X * w[:, None]
        coef = np.linalg.solve(X.T @ Xw, Xw.T @ v[s])
        res = v[s] - X @ coef
        scale = float(np.sum(w * res**2) / max(int(s.sum()) - 2, 1))
        if dv is not None:
            scale = max(scale, 1.0)
        cov = np.linalg.inv(X.T @ Xw) * scale
        rm.append(float(np.median(r[s])))
        vm.append(float(coef[1]))
        em.append(float(np.sqrt(max(cov[1, 1], 0.0))))
    return np.array(rm), np.array(vm), np.array(em)


def main() -> None:
    D, P = Path(sys.argv[1]), Path(sys.argv[2])
    out_name = sys.argv[3] if len(sys.argv) > 3 else "d4_rotation_tie"
    hists_path = Path(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None
    lvm_npz = Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] != "-" else None
    fs.reset_inputs()

    rows = Table.read(fs.uses(D / "NGC5139_relative_input_xeast/hst_pm_rot_rows.ecsv"))
    edges = np.arange(0.0, 300.1, 30.0)
    rc = 0.5 * (edges[1:] + edges[:-1])
    G = Table.read(fs.uses(D / "relative_pm/outer_fields_gaia.ecsv"))
    Rf = {str(r["field"]): float(r["R_arcsec"]) for r in G}

    outer = []
    for stem, names in (
        ("ziliotto", ["Ziliotto patch 0", "Ziliotto patch 1"]),
        ("scalco_f2f3", ["Scalco F2", "Scalco F3"]),
        ("bellini_f1", ["Bellini F1"]),
    ):
        t = Table.read(fs.uses(D / f"relative_pm/outer_rows/{stem}_pm_rot_rows.ecsv"))
        for k, n in enumerate(names):
            outer.append((stem, n, Rf[n], -float(t["mu"][k]), float(t["dmu"][k])))

    gaia = pm_moments(fs.uses(P / "gaia_veldist_pm_2dhist.npz"))
    rg, mg, eg = mean_err(gaia["R"], gaia["mt"], annuli(gaia["R"], 14))

    x = (F1[0] - RA0) * np.cos(np.radians(DEC0)) * 3600.0
    y = (F1[1] - DEC0) * 3600.0
    r = float(np.hypot(x, y))
    persp = -6.1363e-5 * (r / 60.0) * 232.9 / 5.494
    mE, mN = LIB[0] - BULK[0] - persp * x / r, LIB[1] - BULK[1] - persp * y / r
    lib_T = float(-(x * mN - y * mE) / r * KMS)
    lib_e = float(np.hypot(*(ELIB * np.array([-y, x]) / r)) * KMS)

    C = {"ziliotto": fs.DATASET_COLOR["ziliotto"], "scalco_f2f3": fs.DATASET_COLOR["scalco"], "bellini_f1": fs.DATASET_COLOR["bellini"]}
    MK = {"ziliotto": "v", "scalco_f2f3": "^", "bellini_f1": "P"}
    LAB = {"ziliotto": "Ziliotto+26", "scalco_f2f3": "Scalco+21", "bellini_f1": "Bellini+18"}

    has_los = hists_path is not None and hists_path.exists()
    if has_los:
        fig, axes = plt.subplots(1, 2, figsize=(fs.WIDE, 5.2), layout="constrained")
        ax, ax2 = axes[0], axes[1]
    else:
        fig, ax = plt.subplots(figsize=(fs.COLUMN, 5.2), layout="constrained")
        ax2 = None

    # --- Panel (a): Plane-of-sky tangential proper motion ---
    if has_los:
        mh = np.load(fs.uses(hists_path), allow_pickle=True)
        mh_hst = pm_moments(fs.uses(P / "hst_veldist_pm_2dhist.npz"), mh["hst_pm|model|flat"].astype(float))
        mh_gaia = pm_moments(fs.uses(P / "gaia_veldist_pm_2dhist.npz"), mh["gaia_pm|model|flat"].astype(float))
        hst_edges_m = np.array([0.0, 18.0, 32.0, 52.0, 80.0, 115.0, 155.0, 200.0, 250.0, 320.0])
        r_m_h, mt_m_h, _ = mean_err(mh_hst["R"], mh_hst["mt"], annuli(mh_hst["R"], edges=hst_edges_m, min_bins=4))
        r_m_g, mt_m_g, _ = mean_err(mh_gaia["R"], mh_gaia["mt"], annuli(mh_gaia["R"], 14))
        r_mod = np.concatenate([r_m_h, r_m_g])
        mt_mod = np.concatenate([mt_m_h, mt_m_g])
        ord_m = np.argsort(r_mod)
        ax.plot(r_mod[ord_m], mt_mod[ord_m], color="k", lw=1.8, zorder=3, label="Best-fit model")

    ax.errorbar(
        rc, -np.asarray(rows["mu"]), np.asarray(rows["dmu"]),
        color=fs.DATASET_COLOR["hst_pm"], marker="s", mec="k", mfc=fs.DATASET_COLOR["hst_pm"], ls="none", capsize=0,
        zorder=4, label=r"\textit{HST} PM (\textit{Gaia}-anchored rings, fitted)",
    )
    ax.errorbar(
        rg, mg, eg,
        color=fs.DATASET_COLOR["gaia_pm"], marker="s", mec="k", mfc=fs.DATASET_COLOR["gaia_pm"], ls="none", capsize=0,
        zorder=5, label=r"\textit{Gaia} DR4 PM (fitted)",
    )
    seen: set[str] = set()
    for stem, _, R_f, mu, e in outer:
        ax.errorbar(
            R_f, mu, e, color=C[stem], marker=MK[stem], mec="k", mfc=C[stem], ls="none", capsize=0, zorder=6,
            label=None if stem in seen else rf"{LAB[stem]} (\textit{{Gaia}}-anchored, fitted)",
        )
        seen.add(stem)
    ax.errorbar(
        r * 1.05, lib_T, lib_e, color="k", marker="*", ms=12, mec="k", mfc="w", ls="none", capsize=0, zorder=7,
        label="Libralato+18 (bg. galaxies, unfitted)",
    )
    fs.mark_rhl(ax, y_frac=0.96, ha="left")
    ax.set_xscale("log")
    ax.set_xlim(10.0, 2200.0)
    ax.set_ylim(0.0, 10.5)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel(r"Projected radius $R$ (arcsec)")
    ax.set_ylabel(r"Plane-of-sky rotation $\langle v_T\rangle$ (km s$^{-1}$)")
    ax.text(
        0.97, 0.04, r"PMs at $d = 5.494$ kpc ($+v_T$: CCW)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=11.0, color="0.22",
        bbox={"fc": "white", "ec": "none", "alpha": 0.90, "pad": 1.4}, zorder=10,
    )
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.90) if has_los else (0.0, 1.0), fontsize=9.2)
    fs.add_pc_top_axis(ax, label=r"Projected radius $R$ (pc)")

    # --- Panel (b): Line-of-sight rotation curve (MUSE, Gaia DR4 RVS, unfitted SDSS-V LVM, best-fit model) ---
    if ax2 is not None:
        xm, ym = _bin_centroids(P, "veldist")
        Dm = los_moments(fs.uses(P / "veldist_kinematics.ecsv"), mh["veldist|data"].astype(float))
        Mm = los_moments(fs.uses(P / "veldist_kinematics.ecsv"), mh["veldist|model|flat"].astype(float))
        xr, yr = _bin_centroids(P, "rvs_veldist")
        Dr = los_moments(fs.uses(P / "rvs_veldist_kinematics.ecsv"), mh["rvs|data"].astype(float))
        Mr = los_moments(fs.uses(P / "rvs_veldist_kinematics.ecsv"), mh["rvs|model|flat"].astype(float))

        muse_edges = [20.0, 60.0, 110.0, 160.0, 220.0, 300.0]
        rvs_edges = [400.0, 680.0, 950.0, 1400.0]
        r_md, v_md, e_md = _los_rot_profile(xm, ym, Dm["v"], muse_edges)
        r_mm, v_mm, _ = _los_rot_profile(xm, ym, Mm["v"], muse_edges)
        r_rd, v_rd, e_rd = _los_rot_profile(xr, yr, Dr["v"], rvs_edges)
        r_rm, v_rm, _ = _los_rot_profile(xr, yr, Mr["v"], rvs_edges)

        # Combine model LOS curve (exact MUSE & RVS footprints, evaluated smoothly across fitted rings)
        r_los_m = np.concatenate([r_mm, r_rm])
        v_los_m = np.concatenate([v_mm, v_rm])
        ax2.plot(r_los_m, v_los_m, color="k", lw=1.8, marker="o", ms=3.5, zorder=3, label="Best-fit model (at fitted rings)")
        ax2.errorbar(
            r_md, v_md, e_md,
            color=fs.DATASET_COLOR["muse"], marker="o", mec="k", mfc=fs.DATASET_COLOR["muse"], ls="none", capsize=0,
            zorder=5, label="MUSE LOS (fitted)",
        )
        ax2.errorbar(
            r_rd, v_rd, e_rd,
            color=fs.DATASET_COLOR["rvs"], marker="D", mec="k", mfc=fs.DATASET_COLOR["rvs"], ls="none", capsize=0,
            zorder=6, label=r"\textit{Gaia} DR4 RVS (fitted)",
        )

        if lvm_npz is not None and lvm_npz.exists():
            zl = np.load(fs.uses(lvm_npz))
            r_ld, v_ld, e_ld = _los_rot_profile(
                zl["lvm_x"], zl["lvm_y"], zl["lvm_v"], [250.0, 340.0, 440.0, 580.0, 800.0], zl["lvm_dv_eff_RP"]
            )
            ax2.errorbar(
                r_ld, v_ld, e_ld,
                color=fs.PALETTE["rose"], marker="o", ms=7.2, mec=fs.PALETTE["rose"], mfc="w", mew=1.5, ls="none",
                capsize=0, zorder=7, label="SDSS-V LVM LOS (unfitted)",
            )
            print("  LVM LOS profile:", list(zip(r_ld.round(0), v_ld.round(2), e_ld.round(2))))

        fs.mark_rhl(ax2, y_frac=0.96, ha="left")
        ax2.set_xscale("log")
        ax2.set_xlim(10.0, 2200.0)
        ax2.set_ylim(0.0, 10.5)
        ax2.set_yticks([0, 2, 4, 6, 8, 10])
        ax2.set_xlabel(r"Projected radius $R$ (arcsec)")
        ax2.set_ylabel(r"LOS rotation $V_{\rm rot,LOS}$ (km s$^{-1}$)")
        ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=9.8)
        fs.add_pc_top_axis(ax2, label="Projected radius $R$ (pc)")
        fs.letters(axes)

    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | Libralato F1: R={r:.0f}\", mu_T={lib_T:+.2f}+-{lib_e:.2f}")


if __name__ == "__main__":
    main()
