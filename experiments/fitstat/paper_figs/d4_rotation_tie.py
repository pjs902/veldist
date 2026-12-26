"""Paper figure d4: every relative proper-motion dataset tied to one absolute rotation curve by Gaia DR4.

usage: python d4_rotation_tie.py DATAPREP_DIR PACK_DIR [OUT_NAME]
Matches specphot-models/scripts/figstyle.py personal styling via figstyle_ocen.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle_ocen as fs  # noqa: E402
from d2_maps import pm_moments  # noqa: E402
from d3_profiles import annuli, mean_err  # noqa: E402

KMS = 26.0441  # km/s per mas/yr at 5494 pc
RA0, DEC0 = 201.696833, -47.479569  # AvdM10
BULK = np.array([-3.2490, -6.7217])  # Gaia DR4 bulk PM (consistent with pack_p1_final)
LIB, ELIB = np.array([-3.341, -6.557]), np.array([0.028, 0.043])  # Libralato+18 F1
F1 = (201.405500, -47.666722)


def main() -> None:
    D, P = Path(sys.argv[1]), Path(sys.argv[2])
    out_name = sys.argv[3] if len(sys.argv) > 3 else "d4_rotation_tie"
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

    C = {"ziliotto": fs.PALETTE["ochre"], "scalco_f2f3": "#7570b3", "bellini_f1": "0.35"}
    MK = {"ziliotto": "v", "scalco_f2f3": "^", "bellini_f1": "P"}
    LAB = {"ziliotto": "Ziliotto+26", "scalco_f2f3": "Scalco+21", "bellini_f1": "Bellini+18"}

    fig, ax = plt.subplots(figsize=(fs.COLUMN, 5.2), layout="constrained")
    ax.errorbar(
        rc, -np.asarray(rows["mu"]), np.asarray(rows["dmu"]),
        color=fs.DATASET_COLOR["hst_pm"], marker="o", mec="k", mfc=fs.DATASET_COLOR["hst_pm"], ls="none", capsize=0,
        label=r"\textit{Gaia} $-$ \textit{HST} rings",
    )
    ax.errorbar(
        rg, mg, eg,
        color=fs.DATASET_COLOR["gaia_pm"], marker="s", mec="k", mfc=fs.DATASET_COLOR["gaia_pm"], ls="none", capsize=0,
        label=r"\textit{Gaia} DR4 PM bins",
    )
    seen: set[str] = set()
    for stem, _, R_f, mu, e in outer:
        ax.errorbar(
            R_f, mu, e, color=C[stem], marker=MK[stem], mec="k", mfc=C[stem], ls="none", capsize=0,
            label=None if stem in seen else rf"{LAB[stem]} (\textit{{Gaia}} tie)",
        )
        seen.add(stem)
    ax.errorbar(
        r * 1.05, lib_T, lib_e, color="k", marker="*", ms=12, mec="k", mfc="w", ls="none", capsize=0,
        label="Libralato+18 F1 (galaxies)",
    )
    ax.axvline(287.0, color="0.45", ls=":", lw=1.1)
    ax.set_xscale("log")
    ax.set_xlim(10.0, 2200.0)
    ax.set_ylim(0.0, 10.5)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel(r"Projected radius $R$ (arcsec)")
    ax.set_ylabel(r"$\langle\mu_T\rangle$ (km s$^{-1}$)")
    ax.legend(frameon=False, loc="upper left", fontsize=11)

    pdf = fs.save(fig, out_name)
    plt.close(fig)
    print(f"saved {pdf} | Libralato F1: R={r:.0f}\", mu_T={lib_T:+.2f}+-{lib_e:.2f}")


if __name__ == "__main__":
    main()
